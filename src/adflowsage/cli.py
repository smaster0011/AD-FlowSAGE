from __future__ import annotations
import argparse
from .workflows import assemble_network, generate_figures, infer, prepare_inputs, train
from .formal_workflows import aggregate,build_network,render_figures,run_fold,run_grid,validate_formal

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

def validate_formal_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--data-root",required=True); p.add_argument("--output-dir",required=True)
    a=p.parse_args(argv); validate_formal(a.data_root,a.output_dir)

def run_fold_main(argv=None):
    p=argparse.ArgumentParser()
    for name in ("features","train-positives","validation-pairs","test-pairs","augmentation-candidates","regulators"): p.add_argument(f"--{name}")
    p.add_argument("--design",choices=("SOURCE","NODE"),default="SOURCE"); p.add_argument("--fold",type=int,default=0); p.add_argument("--seed",type=int,default=2024); p.add_argument("--feature-mode",default="Full435"); p.add_argument("--depth",type=int,default=1); p.add_argument("--ablation",default="FULL"); p.add_argument("--output-dir",required=True); p.add_argument("--dry-run",action="store_true"); p.add_argument("--fixture-mode",action="store_true")
    a=p.parse_args(argv); paths={k.replace("_","-"):v for k,v in vars(a).items() if k in {"features","train_positives","validation_pairs","test_pairs","augmentation_candidates","regulators"}}
    run_fold(a.output_dir,a.seed,a.feature_mode,a.depth,a.ablation,a.fixture_mode,a.dry_run,design=a.design,fold=a.fold,**paths)

def run_grid_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--output-dir",required=True); p.add_argument("--dry-run",action="store_true",required=True)
    a=p.parse_args(argv); run_grid(a.output_dir)

def aggregate_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--input-csv",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--fixture-mode",action="store_true"); p.add_argument("--validate-only",action="store_true")
    a=p.parse_args(argv); aggregate(a.input_csv,a.output_dir,a.fixture_mode,a.validate_only)

def build_network_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--frozen-network",required=True); p.add_argument("--core37"); p.add_argument("--lowph"); p.add_argument("--output-dir",required=True); p.add_argument("--validate-only",action="store_true")
    a=p.parse_args(argv); build_network(a.frozen_network,a.output_dir,a.core37,a.lowph,a.validate_only)

def render_figures_main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--source-dir",required=True); p.add_argument("--output-dir",required=True)
    a=p.parse_args(argv); render_figures(a.source_dir,a.output_dir)
