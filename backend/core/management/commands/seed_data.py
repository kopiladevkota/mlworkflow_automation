from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from core.models import Project, Dataset, Model, Export, TrainingJob
from datetime import datetime
import random

class Command(BaseCommand):
    help = 'Seed the database with sample data for development'

    def handle(self, *args, **options):
        self.stdout.write('Starting database seeding...')
        
        # Create admin user
        admin_user, created = User.objects.get_or_create(
            username='admin',
            defaults={
                'email': 'admin@example.com',
                'is_staff': True,
                'is_superuser': True
            }
        )
        if created:
            admin_user.set_password('admin123')
            admin_user.save()
            self.stdout.write(self.style.SUCCESS('Created admin user'))
        
        # Create sample projects
        projects = []
        project_names = ['Customer Churn Analysis', 'Sales Prediction', 'Fraud Detection', 'Market Segmentation']
        for name in project_names:
            project, created = Project.objects.get_or_create(
                name=name,
                defaults={
                    'description': f'Sample project for {name}',
                    'created_by': admin_user,
                    'is_active': True
                }
            )
            projects.append(project)
            self.stdout.write(f'{"Created" if created else "Found"} project: {name}')
        
        # Create sample datasets
        for i, project in enumerate(projects[:3]):
            dataset, created = Dataset.objects.get_or_create(
                name=f'{project.name} Dataset',
                defaults={
                    'project': project,
                    'rows': random.randint(1000, 10000),
                    'columns': random.randint(5, 20),
                    'uploaded_by': admin_user,
                    'description': f'Dataset for {project.name}'
                }
            )
            self.stdout.write(f'{"Created" if created else "Found"} dataset: {dataset.name}')
        
        # Create sample models
        model_types = ['classification', 'regression', 'classification']
        statuses = ['completed', 'completed', 'completed']
        for i, project in enumerate(projects[:3]):
            model, created = Model.objects.get_or_create(
                name=f'{project.name} Model',
                defaults={
                    'model_type': model_types[i % len(model_types)],
                    'project': project,
                    'dataset': Dataset.objects.filter(project=project).first(),
                    'target_column': 'target',
                    'features': ['feature1', 'feature2', 'feature3'],
                    'status': statuses[i % len(statuses)],
                    'accuracy': random.uniform(0.75, 0.95),
                    'precision': random.uniform(0.70, 0.93),
                    'recall': random.uniform(0.72, 0.91),
                    'f1_score': random.uniform(0.74, 0.92),
                    'created_by': admin_user,
                    'hyperparameters': {'max_depth': random.randint(3, 8), 'n_estimators': 100},
                    'metrics': {'cross_val_score': random.uniform(0.7, 0.9)}
                }
            )
            self.stdout.write(f'{"Created" if created else "Found"} model: {model.name}')
        
        # Create exports for models
        formats = ['pickle', 'onnx', 'python_code']
        models = Model.objects.all()
        for i, model in enumerate(models[:3]):
            export, created = Export.objects.get_or_create(
                model=model,
                format=formats[i % len(formats)],
                defaults={
                    'file_path': f'/exports/{model.name}.{formats[i % len(formats)]}'
                }
            )
            self.stdout.write(f'{"Created" if created else "Found"} export: {model.name} - {export.format}')
        
        # Create training jobs
        for model in models[:3]:
            job, created = TrainingJob.objects.get_or_create(
                model=model,
                defaults={
                    'status': 'completed',
                    'celery_task_id': f'task_{random.randint(1000, 9999)}',
                    'started_at': datetime.now(),
                    'completed_at': datetime.now()
                }
            )
            self.stdout.write(f'{"Created" if created else "Found"} training job for: {model.name}')
        
        self.stdout.write(self.style.SUCCESS('Database seeding completed successfully!'))