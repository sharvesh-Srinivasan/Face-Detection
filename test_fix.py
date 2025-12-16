#!/usr/bin/env python3
"""Test script to verify FaceNet model is working"""

print("Testing fixed FaceNet model...")

try:
    print("\n1. Testing FaceNetModel import...")
    from facenet_model import FaceNetModel
    print("   OK - FaceNetModel imported")
    
    print("\n2. Initializing FaceNetModel...")
    fm = FaceNetModel()
    print("   OK - FaceNetModel initialized")
    
    print("\n3. Testing ModelComparison import...")
    from model_comparison import ModelComparison
    print("   OK - ModelComparison imported")
    
    print("\n4. Initializing ModelComparison...")
    comp = ModelComparison()
    print(f"   OK - ModelComparison initialized")
    print(f"   Students loaded: {len(comp.students)}")
    
    print("\n" + "="*60)
    print("SUCCESS! All tests passed!")
    print("="*60)
    print("\nYou can now:")
    print("1. Run: python gui.py")
    print("2. Scroll to find the purple button")
    print("3. Click '🔬 Compare Models'")
    print("4. Wait for results (2-5 minutes)")
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
    print("\nTrying to diagnose...")
