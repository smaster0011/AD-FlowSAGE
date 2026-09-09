from __future__ import annotations
import argparse
from .workflows import assemble_network, generate_figures, infer, prepare_inputs, train

def prepare_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--input-dir"); p.add_argument("--output-dir",required=True); p.add_argument("--fixture-mode",action="store_true"); p.add_argument("--validate-only",action="store_true")
    a=p.parse_args(argv); prepare_inputs(a.input_dir,a.output_dir,a.fixture_mode,a.validate_only)
def train_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--prepared",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--steps",type=int,default=2); p.add_argument("--seed",type=int,default=2024); p.add_argument("--fixture-mode",action="store_true")
    a=p.parse_args(argv); train(a.prepared,a.output_dir,a.steps,a.seed,a.fixture_mode)
def infer_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--prepared",required=True); p.add_argument("--checkpoint",required=True); p.add_argument("--output-dir",required=True)
    a=p.parse_args(argv); infer(a.prepared,a.checkpoint,a.output_dir)
def assemble_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--predictions",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--k",type=int,default=15000); p.add_argument("--frozen-network")
    a=p.parse_args(argv); assemble_network(a.predictions,a.output_dir,a.k,a.frozen_network)
def figures_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--source-dir",required=True); p.add_argument("--output-dir",required=True)
    a=p.parse_args(argv); generate_figures(a.source_dir,a.output_dir)

