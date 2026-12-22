# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""SOP-aware evaluation: protocol DSL parsing and step-progress scoring.

Ports the benchmark's SOP layer (paper Sec. 4: SP, SP^(k)) into Arena. The DSL
parser is a verbatim copy of the original -- it has no simulator dependency, so
keeping it byte-identical is what makes the parity test meaningful.
"""
