"""Local presentation server; all experiments run through the existing runner."""
import argparse
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

EXAMPLES = {
    '108': '左手抓取圆底烧瓶，在空中交接给右手，右手将烧瓶放置到加热装置。',
    '101': '右手打开天平门，将称量舟放入天平中心，关门，按去皮，再打开天平门。',
    '106': '右手抓取移液枪并对准试剂瓶瓶口，伸入液面下吸液并移到瓶口上方，移动至漏斗上方排液并保持，最后放回支架。',
}

def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default

def safe_artifact(root, name):
    root = root.resolve()
    path = (root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('artifact unavailable')
    return path

def byte_range(header, size):
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()):
        raise ValueError('invalid range')
    a, b = match.groups()
    start = int(a) if a else max(0, size-int(b))
    end = min(int(b), size-1) if a and b else size-1
    if start > end or start >= size:
        raise ValueError('unsatisfiable range')
    return start, end

def inspect_video(path):
    """Validate decoding; metadata derives from the actual recording."""
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(reader)
        frames = sum(1 for _ in reader)
        if frames == 0: raise ValueError('video contains no frames')
        return {'fps': meta['fps'], 'duration': meta['duration'], 'frames': frames,
                'width': meta['size'][0], 'height': meta['size'][1]}
    finally:
        reader.close()

class Manager:
    def __init__(self, config, root):
        self.config_path = Path(config).resolve()
        self.config = tomllib.loads(self.config_path.read_text())
        self.root = Path(root).resolve(); self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock(); self.active = None; self.process = None
        self.cancelled = set()
        self.scene_ready = set()
        self.secrets = [os.environ.get(self.config['model'].get('api_key_env', ''), '')]

    def clean(self, text):
        for secret in self.secrets:
            if secret: text = text.replace(secret, '[REDACTED]')
        return text

    def start(self, text, mode):
        if not isinstance(text, str) or not text.strip() or len(text)>16000 or mode not in ('compile','replay'):
            raise ValueError('需要非空SOP，模式必须为compile或replay')
        with self.lock:
            if self.active: raise RuntimeError('已有运行中的任务')
            rid = uuid.uuid4().hex
            self.active = rid
            thread = threading.Thread(target=self.work, args=(rid,text,mode), daemon=True)
            thread.start()
            return rid

    def work(self, rid, text, mode):
        try:
            log = self.root/(rid+'.log')
            with log.open('w') as stream:
                self.process = subprocess.Popen([sys.executable, '-m', 'benchmark.sop_pipeline.demo',
                    '--worker', '--config', str(self.config_path), '--out', str(self.root/rid),
                    '--mode', mode, '--text', text], start_new_session=True,
                    stdout=stream, stderr=subprocess.STDOUT)
                if rid in self.cancelled:
                    self.stop_group(self.process)
                self.process.wait()
                if rid in self.cancelled:
                    # Worker exit does not imply simulator descendants have exited.
                    try: os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
            out = self.root/rid
            if not (out/'report.json').exists():
                out.mkdir(exist_ok=True)
                (out/'report.json').write_text(json.dumps({'status':'interrupted' if rid in self.cancelled else 'runtime_error', 'pipeline_completed':False,
                    'error':'worker terminated without report'}))
            videos = []; media_errors = []
            for p in sorted(out.glob('run/videos/**/*.mp4')):
                try:
                    metadata = inspect_video(p)
                    metadata.update(path=str(p.relative_to(out)), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                    videos.append(metadata)
                except Exception as exc:
                    media_errors.append(str(exc)); continue
                import imageio_ffmpeg
                for suffix, key, options in [
                    ('.webm', 'preview', ['-c:v','libvpx-vp9','-b:v','0','-crf','32','-an']),
                    ('.gif', 'animation', ['-vf','fps=10,scale=640:-1','-loop','0'])]:
                    try:
                        preview = p.with_suffix(suffix)
                        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-i', str(p), *options, str(preview)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=120)
                        metadata[key+'_path'] = str(preview.relative_to(out))
                        metadata[key+'_sha256'] = hashlib.sha256(preview.read_bytes()).hexdigest()
                    except Exception as exc: media_errors.append(key+': '+str(exc))
            (out/'media.json').write_text(json.dumps({'run_id':rid, 'status':'available' if videos else 'unavailable',
                'videos':videos, 'errors':media_errors, 'source':'this_run_native_camera', 'time_base':'simulation time',
                'partial':read_json(out/'report.json',{}).get('status') in ('runtime_error','interrupted')}))
        except Exception as exc:
            out = self.root/rid; out.mkdir(exist_ok=True)
            if not (out/'report.json').exists():
                (out/'report.json').write_text(json.dumps({'status':'runtime_error','pipeline_completed':False,'error':self.clean(str(exc))}))
            (out/'media.json').write_text(json.dumps({'run_id':rid,'status':'error','videos':[],'errors':[self.clean(str(exc))]}))
        finally:
            with self.lock: self.active = None; self.process = None

    def cancel(self, rid):
        with self.lock:
            if rid != self.active: raise ValueError('task not running')
            self.cancelled.add(rid)
            if not self.process: return
            proc = self.process
        self.stop_group(proc)

    @staticmethod
    def stop_group(proc):
        try: os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError: return
        def finish():
            time.sleep(8)
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        threading.Thread(target=finish, daemon=True).start()

    def snapshot(self, rid):
        if not re.fullmatch('[a-f0-9]{32}',rid): raise ValueError('invalid run')
        out = self.root/rid
        if not out.exists() and rid != self.active: raise ValueError('unknown run')
        result = {'id':rid,'active':rid==self.active}
        original = out/'model/user_sop.txt'
        result['user_sop'] = original.read_text() if original.exists() else ''
        for key, path in {'state':'state.json','report':'report.json','acceptance':'acceptance.json',
                          'parsed':'model/parsed.json','merge':'merge-report.json','media':'media.json',
                          'binding':'compiled/operation_match/qwen_vl_operation_match.json'}.items():
            result[key] = read_json(out/path)
        result['events'] = []
        try:
            for line in (out/'events.jsonl').read_text().splitlines():
                try: result['events'].append(json.loads(line))
                except ValueError: pass
        except OSError: pass
        logs = []
        for p in (self.root/(rid+'.log'),out/'run/stdout.log'):
            if p.exists():
                with p.open('rb') as f:
                    f.seek(max(0,p.stat().st_size-20000)); logs.append(f.read().decode(errors='replace'))
        result['log'] = self.clean('\n'.join(logs))
        if rid not in self.scene_ready:
            native_log = out/'run/stdout.log'
            if native_log.exists() and 'Completed setting up the environment' in native_log.read_text(errors='replace'):
                self.scene_ready.add(rid)
        result['scene_ready'] = rid in self.scene_ready
        result['attempts'] = len(list((out/'model').glob('attempt-*-request.json')))
        result['artifacts'] = [str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()
            and p.suffix in ('.json','.txt','.toml','.png','.mp4','.webm','.gif')]
        return result

def handler(manager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Run logs live in per-run directories, not the HTTP poll console.

        def valid_host(self):
            return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

        def json(self, value, status=200):
            data = manager.clean(json.dumps(value,ensure_ascii=False)).encode()
            self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            if not self.valid_host(): return self.json({'error':'host rejected'},403)
            path = unquote(urlparse(self.path).path)
            try:
                if path == '/': return self.file(Path(__file__).with_name('demo.html'))
                if path == '/api/health': return self.json({'key_configured':bool(manager.secrets[0]),'active':manager.active, 'resources':{task: all(Path(p).is_file() for p in ([cfg['trajectory']] if cfg.get('trajectory') else [r['path'] for r in cfg.get('stages',[])])) for task,cfg in manager.config.get('tasks',{}).items()}})
                if path == '/api/examples': return self.json([{'id':k,'text':v} for k,v in EXAMPLES.items()])
                match = re.fullmatch(r'/api/runs/([a-f0-9]{32})(?:/artifacts/(.+))?',path)
                if not match: return self.json({'error':'not found'},404)
                rid,name = match.groups()
                if name:
                    p = safe_artifact(manager.root/rid,name)
                    if p.suffix not in ('.json','.txt','.toml','.png','.mp4','.webm','.gif'): raise ValueError('unsupported artifact')
                    return self.file(p)
                return self.json(manager.snapshot(rid))
            except ValueError as exc: self.json({'error':str(exc)},404)

        def file(self,p):
            size=p.stat().st_size; start,end=0,size-1; status=200
            if self.headers.get('Range'):
                try: start,end=byte_range(self.headers['Range'],size); status=206
                except ValueError:
                    self.send_response(416); self.send_header('Content-Range',f'bytes */{size}'); self.end_headers(); return
            self.send_response(status); self.send_header('Content-Type',mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
            self.send_header('Accept-Ranges','bytes'); self.send_header('Content-Length',str(end-start+1))
            self.send_header('X-Content-Type-Options','nosniff')
            if status==206: self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            with p.open('rb') as f:
                f.seek(start); remaining=end-start+1
                while remaining:
                    block=f.read(min(remaining,65536))
                    if not block: break
                    self.wfile.write(block); remaining-=len(block)

        def do_POST(self):
            if not self.valid_host(): return self.json({'error':'host rejected'},403)
            if self.headers.get('Origin') not in (None, 'http://'+self.headers.get('Host','')):
                return self.json({'error':'origin rejected'},403)
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<65536: raise ValueError('invalid body length')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict): raise ValueError('JSON object required')
                if self.path=='/api/runs': return self.json({'id':manager.start(data.get('text'),data.get('mode'))},202)
                match=re.fullmatch(r'/api/runs/([a-f0-9]{32})/cancel',self.path)
                if match: manager.cancel(match[1]); return self.json({'status':'cancelling'})
                raise ValueError('unknown endpoint')
            except RuntimeError as exc: self.json({'error':str(exc)},409)
            except (ValueError,TypeError) as exc: self.json({'error':str(exc)},400)
    return Handler

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='benchmark/sop_pipeline/configs/demo.local.toml')
    p.add_argument('--out',default='runs/sop-demo'); p.add_argument('--port',type=int,default=8765)
    p.add_argument('--open-browser', action='store_true'); p.add_argument('--worker',action='store_true'); p.add_argument('--text'); p.add_argument('--mode',default='compile')
    args=p.parse_args()
    if args.worker:
        from .experiment import run_experiment
        config=tomllib.loads(Path(args.config).read_text()); config['runtime']['record_video']=True
        run_experiment(config,args.text,args.out,mode=args.mode)
    else:
        manager=Manager(args.config,args.out)
        server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(manager))
        print(f'Labimus: http://127.0.0.1:{args.port}',flush=True)
        if args.open_browser:
            import webbrowser
            threading.Timer(1, lambda: webbrowser.open(f'http://127.0.0.1:{args.port}')).start()
        try: server.serve_forever()
        finally:
            if manager.active: manager.cancel(manager.active)
            server.server_close()

if __name__=='__main__': main()
