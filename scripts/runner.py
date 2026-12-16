import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyberqwen.build import main
def run(stage):
    sys.argv.insert(1, stage)
    main()
