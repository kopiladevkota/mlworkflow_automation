# backend/retrain_models.py
import os
import django
from pathlib import Path

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'automl_backend.settings')
django.setup()

from core.models import Model
from ml.auto_ml import train_model

def retrain_all_models():
    """Retrain all models to fix the format issue"""
    models = Model.objects.filter(status='completed')
    print(f"🔄 Found {models.count()} models to retrain")
    
    for model in models:
        if not model.dataset or not model.dataset.file:
            print(f"⚠️ Skipping {model.name} - no dataset")
            continue
        
        print(f"\n🔄 Retraining {model.name} (ID: {model.id})...")
        try:
            result = train_model(
                model_id=model.id,
                dataset_path=model.dataset.file.path,
                target_column=model.target_column,
                model_type=model.model_type
            )
            if result.get('success'):
                print(f"✅ {model.name} retrained successfully!")
                print(f"   Accuracy: {result.get('accuracy', 'N/A')}")
            else:
                print(f"❌ Failed: {result.get('error')}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    retrain_all_models()