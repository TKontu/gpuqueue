"""Console entry points for an installed gpuqueue. The `gq` client itself is the single file bin/gq."""
import importlib.machinery
import importlib.util
import sys

from .server import asset


def gq():
    loader = importlib.machinery.SourceFileLoader("gq_client", asset("bin", "gq"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("gq_client", loader))
    sys.dont_write_bytecode = True
    loader.exec_module(mod)
    mod.main()
