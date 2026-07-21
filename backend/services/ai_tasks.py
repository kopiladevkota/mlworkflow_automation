# backend/services/ai_tasks.py
from celery import shared_task
from core.models import Model, Dataset, TrainingJob
from datetime import datetime
import traceback

@shared_task
def run_ai_pipeline(model_id):
    """AI-powered automated ML pipeline"""
    
    try:
        # Get model and dataset
        model = Model.objects.get(id=model_id)
        dataset = model.dataset
        
        if not dataset or not dataset.file:
            raise ValueError(f"Dataset not found for model {model_id}")
        
        # Update training job
        training_job = TrainingJob.objects.create(
            model=model,
            status='running',
            started_at=datetime.now()
        )
        
        # Import AI Agent
        from ml.ai_agent import AIAgent
        
        # Initialize AI Agent
        agent = AIAgent()
        
        # Run the pipeline
        report = agent.run(
            dataset_path=dataset.file.path,
            target_col=model.target_column
        )
        
        # Update model with results
        model.status = 'completed'
        
        # Extract accuracy from evaluation
        evaluation = report.get('evaluation', {})
        if 'accuracy' in evaluation:
            model.accuracy = evaluation['accuracy']
        elif 'r2_score' in evaluation:
            model.accuracy = evaluation['r2_score']
        else:
            model.accuracy = 0.0
        
        model.metrics = evaluation
        model.hyperparameters = report.get('hyperparameter_tuning', {}).get('best_params', {})
        model.save()
        
        # Update training job
        training_job.status = 'completed'
        training_job.completed_at = datetime.now()
        training_job.save()
        
        # Generate recommendation
        recommendation = agent.get_recommendation()
        
        return {
            'success': True,
            'report': report,
            'recommendation': recommendation,
            'model_id': model_id,
            'accuracy': float(model.accuracy) if model.accuracy else None
        }
        
    except Exception as e:
        # Log the error
        error_trace = traceback.format_exc()
        print(f"AI Pipeline error for model {model_id}: {str(e)}")
        print(error_trace)
        
        # Update model with error status
        try:
            Model.objects.filter(id=model_id).update(status='failed')
            TrainingJob.objects.create(
                model_id=model_id,
                status='failed',
                error_message=str(e),
                started_at=datetime.now(),
                completed_at=datetime.now()
            )
        except Exception as db_error:
            print(f"Error updating database: {db_error}")
        
        return {'success': False, 'error': str(e), 'traceback': error_trace}