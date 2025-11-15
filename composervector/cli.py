#!/usr/bin/env python3
"""
CLI script for running NotaGen steering experiments with the new architecture.
"""
import argparse
import sys
import os
from pathlib import Path

# Add composervector to path
sys.path.insert(0, str(Path(__file__).parent))

from steer.steering_notagen import run_steering_experiment
from composervector.scripts.analysis import run_analysis_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Run NotaGen steering experiments and analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run steering experiment with default settings
  python %(prog)s generate --beethoven-file data/Beethoven.abc
  
  # Run with custom parameters
  python %(prog)s generate --beethoven-file data/Beethoven.abc --strengths 0.0 0.3 0.6 --pieces 2 --composer beethoven --consumers text activations
  
  # Run analysis on collected data
  python %(prog)s analyze
  
  # Force regather data and run analysis
  python %(prog)s analyze --regather
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Generate command
    gen_parser = subparsers.add_parser('generate', help='Generate music with steering')
    gen_parser.add_argument('--beethoven-file', 
                           default="data/Beethoven.abc",
                           help='Path to Beethoven ABC file for steering vector extraction')
    gen_parser.add_argument('--strengths', nargs='+', type=float,
                           default=[0.0, 0.2, 0.5],
                           help='Steering strengths to test')
    gen_parser.add_argument('--pieces', type=int, default=1,
                           help='Number of pieces per strength')
    gen_parser.add_argument('--composer', default="beethoven",
                           help='Composer name for file organization')
    gen_parser.add_argument('--seconds', type=int, default=30,
                           help='Generation length in seconds')
    gen_parser.add_argument('--consumers', nargs='+',
                           default=['text', 'activations'],
                           choices=['text', 'audio', 'activations'],
                           help='Consumers to enable')
    
    # Analysis command
    analysis_parser = subparsers.add_parser('analyze', help='Run analysis on collected activations')
    analysis_parser.add_argument('--regather', action='store_true',
                                help='Force regathering data from scratch')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show information about the system')
    
    args = parser.parse_args()
    
    if args.command == 'generate':
        # Resolve beethoven file path
        beethoven_path = Path(args.beethoven_file)
        if not beethoven_path.is_absolute():
            beethoven_path = Path(__file__).parent / beethoven_path
        
        if not beethoven_path.exists():
            print(f"Error: Beethoven file not found: {beethoven_path}")
            print("\nAvailable files in data/:")
            data_dir = Path(__file__).parent / "data"
            if data_dir.exists():
                for f in data_dir.glob("*.abc"):
                    print(f"  {f.name}")
            return 1
        
        print(f"Running steering experiment with:")
        print(f"  Beethoven file: {beethoven_path}")
        print(f"  Strengths: {args.strengths}")
        print(f"  Pieces per strength: {args.pieces}")
        print(f"  Consumers: {args.consumers}")
        
        try:
            run_steering_experiment(
                beethoven_file=str(beethoven_path),
                steering_strengths=args.strengths,
                pieces_per_strength=args.pieces
            )
            print("\n✓ Steering experiment completed successfully!")
            return 0
        except Exception as e:
            print(f"\n✗ Steering experiment failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    elif args.command == 'analyze':
        print("Running analysis pipeline...")
        try:
            run_analysis_pipeline(force_regather=args.regather)
            print("\n✓ Analysis completed successfully!")
            return 0
        except Exception as e:
            print(f"\n✗ Analysis failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    elif args.command == 'info':
        from composervector.utils.paths import get_base_dir, analysis_root
        import glob
        
        print("=== composervector System Information ===")
        print(f"Base directory: {get_base_dir()}")
        print(f"Analysis directory: {analysis_root()}")
        
        # Show available runs
        pattern = os.path.join(get_base_dir(), "*", "composer=*", "*.npy")
        activation_files = glob.glob(pattern)
        
        if activation_files:
            print(f"\nFound {len(activation_files)} activation files:")
            runs = set()
            composers = set()
            layers = set()
            
            for f in activation_files[:10]:  # Show first 10
                parts = Path(f).parts
                for part in parts:
                    if "composer=" in part:
                        composers.add(part.replace("composer=", ""))
                    elif "-" in part and "_" in part and len(part) == 19:  # timestamp format
                        runs.add(part)
                layer = Path(f).stem
                layers.add(layer)
                
            print(f"  Runs: {len(runs)} (e.g., {sorted(runs)[:3]})")
            print(f"  Composers: {sorted(composers)}")
            print(f"  Layers: {sorted(layers)[:5]}...")
        else:
            print("\nNo activation files found. Run 'generate' command first.")
            
        return 0
    
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())
