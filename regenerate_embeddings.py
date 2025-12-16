"""
Regenerate Missing Embeddings

This script scans TrainingImage folders and regenerates embeddings 
for any student that has training images but no embeddings file.
"""

import os
from utils import generate_embeddings_for_user, TRAINING_DIR, EMBEDDING_DIR

def regenerate_missing_embeddings():
    """Find and regenerate embeddings for students with missing embeddings"""
    
    print("🔍 Scanning for students with missing embeddings...")
    print("="*60)
    
    if not os.path.exists(TRAINING_DIR):
        print(f"❌ Training directory not found: {TRAINING_DIR}")
        return
    
    # Get all training folders
    training_folders = [f for f in os.listdir(TRAINING_DIR) 
                       if os.path.isdir(os.path.join(TRAINING_DIR, f))]
    
    if not training_folders:
        print("❌ No training folders found!")
        return
    
    print(f"📁 Found {len(training_folders)} training folders\n")
    
    missing_count = 0
    regenerated_count = 0
    
    for folder_name in training_folders:
        # Parse folder name (format: Name_ID)
        if '_' not in folder_name:
            print(f"⚠️  Skipping invalid folder name: {folder_name}")
            continue
        
        parts = folder_name.rsplit('_', 1)
        if len(parts) != 2:
            print(f"⚠️  Skipping invalid folder format: {folder_name}")
            continue
        
        name = parts[0]
        student_id = parts[1]
        
        # Check if embedding exists
        embedding_file = os.path.join(EMBEDDING_DIR, f"{folder_name}.pkl")
        
        if not os.path.exists(embedding_file):
            missing_count += 1
            print(f"❌ Missing embedding: {name} (ID: {student_id})")
            
            # Count training images
            training_path = os.path.join(TRAINING_DIR, folder_name)
            image_count = len([f for f in os.listdir(training_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            print(f"   📸 Training images found: {image_count}")
            
            if image_count == 0:
                print(f"   ⚠️  No training images - skipping")
                continue
            
            # Regenerate embeddings
            try:
                print(f"   🔄 Regenerating embeddings...")
                generate_embeddings_for_user(name, student_id)
                print(f"   ✅ Successfully generated embeddings!")
                regenerated_count += 1
            except Exception as e:
                print(f"   ❌ Failed to generate embeddings: {e}")
            
            print()
        else:
            print(f"✅ {name} (ID: {student_id}) - embeddings exist")
    
    print("="*60)
    print(f"\n📊 Summary:")
    print(f"   Total students: {len(training_folders)}")
    print(f"   Missing embeddings: {missing_count}")
    print(f"   Successfully regenerated: {regenerated_count}")
    
    if regenerated_count > 0:
        print(f"\n🎉 Regenerated {regenerated_count} embeddings!")
        print("   ✅ Your face recognition system is now updated!")
    elif missing_count == 0:
        print("\n✅ All embeddings are up to date!")
    else:
        print("\n⚠️  Some embeddings could not be regenerated.")
        print("   Check the training images for those students.")

if __name__ == "__main__":
    regenerate_missing_embeddings()
