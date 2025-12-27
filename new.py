#!/usr/bin/env python3
"""
Simple test to run the GUI
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    print("Testing GUI import...")
    from gui_application import ShadowEyeGUI
    print("✅ GUI import successful!")
    
    print("Creating GUI application...")
    app = ShadowEyeGUI()
    print("✅ GUI created successfully!")
    
    print("Starting GUI...")
    app.run()
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()