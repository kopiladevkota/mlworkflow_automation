from celery import shared_task
from core.models import Model, TrainingJob
from ml.auto_ml import train_model
from datetime import datetime

@shared_task
def run_training(model_id):
    """Celery task to train a model"""
    try:
        # Create training job record
        job = TrainingJob.objects.create(
            model_id=model_id,
            status='running',
            started_at=datetime.now()
        )
        
        # Get model details
        model = Model.objects.get(id=model_id)
        dataset = model.dataset
        
        # Train model
        result = train_model(
            model_id=model_id,
            dataset_path=dataset.file.path,
            target_column=model.target_column,
            model_type=model.model_type
        )
        
        # Update job status
        job.status = 'completed' if result['success'] else 'failed'
        job.completed_at = datetime.now()
        job.error_message = result.get('error', '')
        job.save()
        
        return result
        
    except Exception as e:
        TrainingJob.objects.create(
            model_id=model_id,
            status='failed',
            error_message=str(e),
            started_at=datetime.now(),
            completed_at=datetime.now()
        )
        return {'success': False, 'error': str(e)}