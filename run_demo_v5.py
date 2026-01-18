#!/usr/bin/env python3
"""
Launcher script for DVF Viewer v5
Run this from the project root directory
"""

import sys
import os

# Add demo_v5 to path
demo_v5_path = os.path.join(os.path.dirname(__file__), 'demo_v5')
sys.path.insert(0, demo_v5_path)

# Also ensure utilities can be found
project_root = os.path.dirname(__file__)
sys.path.insert(0, project_root)

# Run the application
if __name__ == "__main__":
    from demo_v5.main import main
    main()
