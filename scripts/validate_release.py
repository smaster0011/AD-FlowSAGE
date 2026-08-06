from pathlib import Path
import argparse,hashlib
def main():
 p=argparse.ArgumentParser();p.add_argument("--release-root",default=Path(__file__).resolve().parents[1]);a=p.parse_args();root=Path(a.release_root);assert (root/"SHA256SUMS").is_file();print("release_structure=PASS")
if __name__=="__main__":main()
