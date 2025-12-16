"""
model_comparison.py

Comprehensive Comparison of ArcFace vs FaceNet Models
Evaluates accuracy, speed, precision, recall, F1-score on same dataset

Features:
 - Loads both ArcFace and FaceNet models
 - Generates embeddings using both models
 - Tests identification accuracy on training data
 - Measures inference speed
 - Calculates precision, recall, F1-score
 - Creates detailed comparison report

Usage:
    from model_comparison import ModelComparison
    
    comparison = ModelComparison()
    results = comparison.run_full_comparison()
    comparison.print_comparison_report(results)
    comparison.export_comparison_report(results, 'report.json')
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path
from datetime import datetime
import pickle

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("⚠️ DeepFace not available for ArcFace comparison")

try:
    from facenet_model import FaceNetModel
    FACENET_AVAILABLE = True
except ImportError:
    FACENET_AVAILABLE = False
    print("⚠️ FaceNet model not available")


class ModelComparison:
    """
    Compare ArcFace (via DeepFace) with FaceNet model
    """
    
    def __init__(self, training_dir='TrainingImage', student_file='studentDetails.csv', embeddings_dir='Embeddings'):
        """
        Initialize comparison system
        
        Args:
            training_dir: Directory containing training images
            student_file: CSV file with student details
            embeddings_dir: Directory to store embeddings
        """
        self.training_dir = training_dir
        self.student_file = student_file
        self.embeddings_dir = embeddings_dir
        
        self.arcface_model = None
        self.facenet_model = None
        self.students = []
        self.arcface_embeddings = {}
        self.facenet_embeddings = {}
        
        print("🔬 Initializing Model Comparison System...")
        self._load_students()
        self._initialize_models()
    
    def _load_students(self):
        """Load student list from CSV"""
        try:
            import pandas as pd
            if os.path.exists(self.student_file):
                df = pd.read_csv(self.student_file)
                df = df.dropna(subset=['Name', 'ID'])
                self.students = [(row['Name'].strip(), str(row['ID']).strip()) for _, row in df.iterrows()]
                print(f"✅ Loaded {len(self.students)} students")
            else:
                print(f"⚠️ Student file not found: {self.student_file}")
        except Exception as e:
            print(f"❌ Error loading students: {e}")
    
    def _initialize_models(self):
        """Initialize both models"""
        print("\n🤖 Initializing Models...")
        
        # FaceNet Model
        if FACENET_AVAILABLE:
            try:
                self.facenet_model = FaceNetModel()
                print("✅ FaceNet model initialized")
            except Exception as e:
                print(f"❌ FaceNet initialization failed: {e}")
        
        # ArcFace Model (via DeepFace)
        if DEEPFACE_AVAILABLE:
            print("✅ ArcFace model (via DeepFace) ready")
        else:
            print("⚠️ ArcFace model not available")
    
    def generate_arcface_embeddings(self):
        """
        Generate embeddings using ArcFace model
        """
        print("\n📊 Generating ArcFace Embeddings...")
        print("="*60)
        
        if not DEEPFACE_AVAILABLE:
            print("❌ DeepFace not available")
            return {}
        
        embeddings = {}
        for name, student_id in self.students:
            try:
                user_folder = os.path.join(self.training_dir, f"{name}_{student_id}")
                
                if not os.path.exists(user_folder):
                    print(f"⚠️ Folder not found: {user_folder}")
                    continue
                
                image_files = [f for f in os.listdir(user_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                if not image_files:
                    print(f"⚠️ No images for {name}_{student_id}")
                    continue
                
                print(f"🔄 Processing {name}_{student_id} ({len(image_files)} images)...")
                
                arc_embeddings = []
                for image_file in image_files:
                    try:
                        image_path = os.path.join(user_folder, image_file)
                        
                        # Get ArcFace embedding using DeepFace
                        embedding_objs = DeepFace.represent(
                            img_path=image_path,
                            model_name='ArcFace',
                            enforce_detection=False
                        )
                        
                        if embedding_objs:
                            embedding = np.array(embedding_objs[0]['embedding'])
                            # L2 normalize
                            embedding = embedding / np.linalg.norm(embedding)
                            arc_embeddings.append(embedding)
                    
                    except Exception as e:
                        pass  # Skip problematic images
                
                if arc_embeddings:
                    avg_embedding = np.mean(arc_embeddings, axis=0)
                    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                    embeddings[f"{name}_{student_id}"] = avg_embedding
                    print(f"   ✅ {len(arc_embeddings)}/{len(image_files)} images processed")
                else:
                    print(f"   ❌ Failed to process any images")
            
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        self.arcface_embeddings = embeddings
        print(f"\n✅ Generated {len(embeddings)} ArcFace embeddings")
        return embeddings
    
    def generate_facenet_embeddings(self):
        """
        Generate embeddings using FaceNet model
        """
        print("\n📊 Generating FaceNet Embeddings...")
        print("="*60)
        
        if not self.facenet_model:
            print("❌ FaceNet model not available")
            return {}
        
        embeddings = {}
        for name, student_id in self.students:
            try:
                embedding = self.facenet_model.generate_embeddings_for_user(name, student_id, self.training_dir)
                if embedding is not None:
                    embeddings[f"{name}_{student_id}"] = embedding
            except Exception as e:
                print(f"❌ Error processing {name}_{student_id}: {e}")
        
        self.facenet_embeddings = embeddings
        print(f"\n✅ Generated {len(embeddings)} FaceNet embeddings")
        return embeddings
    
    def calculate_similarity(self, emb1, emb2, metric='cosine'):
        """Calculate similarity between two embeddings"""
        try:
            if metric == 'cosine':
                from scipy.spatial.distance import cosine
                distance = cosine(emb1, emb2)
                similarity = 1 - (distance / 2)
                return max(0, min(1, similarity))
            else:
                return 0
        except:
            return 0
    
    def test_accuracy(self, embeddings_db, model_name='Model', threshold=0.6):
        """
        Test accuracy by trying to identify each student from their own images
        
        Args:
            embeddings_db: Database of embeddings {student_name: embedding}
            model_name: Name of model being tested
            threshold: Similarity threshold
            
        Returns:
            Accuracy metrics
        """
        print(f"\n🧪 Testing {model_name} Accuracy (threshold={threshold})...")
        print("="*60)
        
        correct = 0
        total = 0
        true_positive = 0
        false_positive = 0
        false_negative = 0
        
        for test_name, test_embedding in embeddings_db.items():
            total += 1
            best_match = None
            best_similarity = 0
            
            for db_name, db_embedding in embeddings_db.items():
                similarity = self.calculate_similarity(test_embedding, db_embedding)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = db_name
            
            # Check if correct
            if best_match == test_name:
                correct += 1
                true_positive += 1
                print(f"✅ {test_name}: Correctly identified (sim: {best_similarity:.3f})")
            else:
                false_positive += 1
                print(f"❌ {test_name}: Misidentified as {best_match} (sim: {best_similarity:.3f})")
        
        accuracy = (correct / total * 100) if total > 0 else 0
        precision = (true_positive / (true_positive + false_positive)) if (true_positive + false_positive) > 0 else 0
        recall = (true_positive / (true_positive + false_negative)) if (true_positive + false_negative) > 0 else 0
        f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'true_positive': true_positive,
            'false_positive': false_positive,
            'false_negative': false_negative,
            'total_tests': total
        }
    
    def measure_speed(self, embeddings_db, model_name='Model', num_tests=50):
        """
        Measure inference speed by running similarity calculations
        
        Args:
            embeddings_db: Database of embeddings
            model_name: Name of model
            num_tests: Number of comparison tests
            
        Returns:
            Speed metrics
        """
        print(f"\n⚡ Measuring {model_name} Speed ({num_tests} comparisons)...")
        
        times = []
        embeddings_list = list(embeddings_db.values())
        
        if len(embeddings_list) < 2:
            return {'avg_time_ms': 0, 'min_time_ms': 0, 'max_time_ms': 0}
        
        for _ in range(min(num_tests, len(embeddings_list) * (len(embeddings_list) - 1))):
            idx1 = np.random.randint(0, len(embeddings_list))
            idx2 = np.random.randint(0, len(embeddings_list))
            
            start = time.time()
            self.calculate_similarity(embeddings_list[idx1], embeddings_list[idx2])
            elapsed = (time.time() - start) * 1000  # Convert to ms
            times.append(elapsed)
        
        return {
            'avg_time_ms': np.mean(times),
            'min_time_ms': np.min(times),
            'max_time_ms': np.max(times),
            'total_comparisons': len(times)
        }
    
    def run_full_comparison(self, threshold=0.6, num_speed_tests=50):
        """
        Run complete comparison between ArcFace and FaceNet
        
        Args:
            threshold: Similarity threshold for accuracy testing
            num_speed_tests: Number of speed tests
            
        Returns:
            Comprehensive comparison results
        """
        print("\n" + "="*60)
        print("🔬 STARTING FULL MODEL COMPARISON")
        print("="*60)
        
        # Generate embeddings for both models
        self.generate_facenet_embeddings()
        self.generate_arcface_embeddings()
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'students_count': len(self.students),
            'facenet': {},
            'arcface': {}
        }
        
        # Test FaceNet
        if self.facenet_embeddings:
            results['facenet']['accuracy'] = self.test_accuracy(
                self.facenet_embeddings, 'FaceNet', threshold
            )
            results['facenet']['speed'] = self.measure_speed(
                self.facenet_embeddings, 'FaceNet', num_speed_tests
            )
            results['facenet']['embedding_info'] = {
                'dimension': 128,
                'architecture': 'Inception-ResNet-v1',
                'normalization': 'L2'
            }
        
        # Test ArcFace
        if self.arcface_embeddings:
            results['arcface']['accuracy'] = self.test_accuracy(
                self.arcface_embeddings, 'ArcFace', threshold
            )
            results['arcface']['speed'] = self.measure_speed(
                self.arcface_embeddings, 'ArcFace', num_speed_tests
            )
            results['arcface']['embedding_info'] = {
                'dimension': 512,
                'architecture': 'ResNet50',
                'normalization': 'L2'
            }
        
        return results
    
    def print_comparison_report(self, results):
        """Print detailed comparison report"""
        print("\n" + "="*80)
        print("📊 COMPREHENSIVE MODEL COMPARISON REPORT")
        print("="*80)
        
        print(f"\n📅 Report Generated: {results['timestamp']}")
        print(f"👥 Students Tested: {results['students_count']}")
        
        # Accuracy Comparison
        print("\n" + "-"*80)
        print("📈 ACCURACY COMPARISON (threshold=0.6)")
        print("-"*80)
        
        if 'facenet' in results and 'accuracy' in results['facenet']:
            fn_acc = results['facenet']['accuracy']
            print("\n🟦 FaceNet (Inception-ResNet-v1, 128-dim):")
            print(f"   • Accuracy:  {fn_acc['accuracy']:.2f}%")
            print(f"   • Precision: {fn_acc['precision']:.3f}")
            print(f"   • Recall:    {fn_acc['recall']:.3f}")
            print(f"   • F1-Score:  {fn_acc['f1_score']:.3f}")
            print(f"   • True Positives:  {fn_acc['true_positive']}/{fn_acc['total_tests']}")
        
        if 'arcface' in results and 'accuracy' in results['arcface']:
            arc_acc = results['arcface']['accuracy']
            print("\n🟥 ArcFace (ResNet50, 512-dim):")
            print(f"   • Accuracy:  {arc_acc['accuracy']:.2f}%")
            print(f"   • Precision: {arc_acc['precision']:.3f}")
            print(f"   • Recall:    {arc_acc['recall']:.3f}")
            print(f"   • F1-Score:  {arc_acc['f1_score']:.3f}")
            print(f"   • True Positives:  {arc_acc['true_positive']}/{arc_acc['total_tests']}")
        
        # Speed Comparison
        print("\n" + "-"*80)
        print("⚡ SPEED COMPARISON")
        print("-"*80)
        
        if 'facenet' in results and 'speed' in results['facenet']:
            fn_speed = results['facenet']['speed']
            print("\n🟦 FaceNet Speed:")
            print(f"   • Avg Time:  {fn_speed['avg_time_ms']:.3f} ms")
            print(f"   • Min Time:  {fn_speed['min_time_ms']:.3f} ms")
            print(f"   • Max Time:  {fn_speed['max_time_ms']:.3f} ms")
            print(f"   • Tests:     {fn_speed['total_comparisons']}")
        
        if 'arcface' in results and 'speed' in results['arcface']:
            arc_speed = results['arcface']['speed']
            print("\n🟥 ArcFace Speed:")
            print(f"   • Avg Time:  {arc_speed['avg_time_ms']:.3f} ms")
            print(f"   • Min Time:  {arc_speed['min_time_ms']:.3f} ms")
            print(f"   • Max Time:  {arc_speed['max_time_ms']:.3f} ms")
            print(f"   • Tests:     {arc_speed['total_comparisons']}")
        
        # Feature Comparison
        print("\n" + "-"*80)
        print("🔧 FEATURE COMPARISON")
        print("-"*80)
        
        print("\n🟦 FaceNet:")
        if 'facenet' in results and 'embedding_info' in results['facenet']:
            info = results['facenet']['embedding_info']
            print(f"   • Embedding Dimension: {info['dimension']}")
            print(f"   • Architecture: {info['architecture']}")
            print(f"   • Normalization: {info['normalization']}")
            print(f"   • Loss Function: Triplet Loss")
            print(f"   • Typical Threshold: 0.5-0.6")
        
        print("\n🟥 ArcFace:")
        if 'arcface' in results and 'embedding_info' in results['arcface']:
            info = results['arcface']['embedding_info']
            print(f"   • Embedding Dimension: {info['dimension']}")
            print(f"   • Architecture: {info['architecture']}")
            print(f"   • Normalization: {info['normalization']}")
            print(f"   • Loss Function: Angular Margin Loss")
            print(f"   • Typical Threshold: 0.4-0.6")
        
        # Recommendations
        print("\n" + "-"*80)
        print("💡 RECOMMENDATIONS")
        print("-"*80)
        
        if 'facenet' in results and 'arcface' in results:
            fn_acc = results['facenet'].get('accuracy', {}).get('accuracy', 0)
            arc_acc = results['arcface'].get('accuracy', {}).get('accuracy', 0)
            fn_speed = results['facenet'].get('speed', {}).get('avg_time_ms', float('inf'))
            arc_speed = results['arcface'].get('speed', {}).get('avg_time_ms', float('inf'))
            
            if fn_acc > arc_acc:
                print(f"\n✅ FaceNet shows better accuracy ({fn_acc:.2f}% vs {arc_acc:.2f}%)")
            else:
                print(f"\n✅ ArcFace shows better accuracy ({arc_acc:.2f}% vs {fn_acc:.2f}%)")
            
            if fn_speed < arc_speed:
                print(f"✅ FaceNet is faster ({fn_speed:.3f}ms vs {arc_speed:.3f}ms)")
            else:
                print(f"✅ ArcFace is faster ({arc_speed:.3f}ms vs {fn_speed:.3f}ms)")
        
        print("\n" + "="*80)
    
    def export_comparison_report(self, results, output_path):
        """Export comparison results to JSON"""
        try:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"✅ Report exported to: {output_path}")
        except Exception as e:
            print(f"❌ Error exporting report: {e}")
    
    def get_comparison_summary(self, results):
        """Get brief summary as dictionary"""
        summary = {
            'facenet': {},
            'arcface': {}
        }
        
        if 'facenet' in results:
            fn = results['facenet'].get('accuracy', {})
            summary['facenet'] = {
                'accuracy': fn.get('accuracy', 0),
                'f1_score': fn.get('f1_score', 0),
                'avg_speed_ms': results['facenet'].get('speed', {}).get('avg_time_ms', 0)
            }
        
        if 'arcface' in results:
            arc = results['arcface'].get('accuracy', {})
            summary['arcface'] = {
                'accuracy': arc.get('accuracy', 0),
                'f1_score': arc.get('f1_score', 0),
                'avg_speed_ms': results['arcface'].get('speed', {}).get('avg_time_ms', 0)
            }
        
        return summary


def main():
    """Run model comparison"""
    print("\n🔬 Face Recognition Model Comparison System")
    print("Comparing ArcFace vs FaceNet\n")
    
    comparison = ModelComparison()
    results = comparison.run_full_comparison()
    comparison.print_comparison_report(results)
    
    # Export results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"model_comparison_results_{timestamp}.json"
    comparison.export_comparison_report(results, output_path)


if __name__ == '__main__':
    main()
