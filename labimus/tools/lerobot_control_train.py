"""Run the unchanged native LeRobot trainer with explicit saved-image guards."""
from contextlib import ExitStack
import json
import os
import sys


def main():
    from lerobot.scripts import lerobot_train
    if '--help' in sys.argv or '-h' in sys.argv:
        lerobot_train.main()
        return
    from labimus.training.image_contract import IMAGE_SIZE_ENV, image_size
    from labimus.tools.lerobot_image_train import image_training_factories

    with ExitStack() as stack:
        declared_size = json.loads(os.environ.get(IMAGE_SIZE_ENV, 'null'))
        if declared_size is not None:
            stack.enter_context(image_training_factories(lerobot_train, image_size(declared_size)))
        lerobot_train.main()


if __name__ == '__main__':
    main()
