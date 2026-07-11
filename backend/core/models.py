from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone

class Project(models.Model):
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name='projects')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)
    
    def __str__(self):
        return self.name

class Dataset(models.Model):
    name = models.CharField(max_length=200)
    file = models.FileField(upload_to='datasets/')
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='datasets')
    rows = models.IntegerField(default=0)
    columns = models.IntegerField(default=0)
    uploaded_by = models.ForeignKey(User, on_delete=models.CASCADE)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    description = models.TextField(blank=True)
    
    def __str__(self):
        return f"{self.name} - {self.project.name}"

class Model(models.Model):
    MODEL_TYPES = [
        ('classification', 'Classification'),
        ('regression', 'Regression'),
        ('clustering', 'Clustering'),
        ('timeseries', 'Time Series'),
    ]
    
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('training', 'Training'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    name = models.CharField(max_length=200)
    model_type = models.CharField(max_length=50, choices=MODEL_TYPES)
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='models')
    dataset = models.ForeignKey(Dataset, on_delete=models.SET_NULL, null=True, related_name='models')
    target_column = models.CharField(max_length=100)
    features = models.JSONField(default=list)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    accuracy = models.FloatField(null=True, blank=True)
    precision = models.FloatField(null=True, blank=True)
    recall = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    file_path = models.CharField(max_length=500, blank=True)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    training_time = models.FloatField(null=True, blank=True)  # in seconds
    hyperparameters = models.JSONField(default=dict)
    metrics = models.JSONField(default=dict)
    
    def __str__(self):
        return f"{self.name} - {self.model_type}"

class Export(models.Model):
    FORMAT_CHOICES = [
        ('pickle', 'Pickle'),
        ('onnx', 'ONNX'),
        ('python_code', 'Python Code'),
        ('notebook', 'Jupyter Notebook'),
        ('fastapi_code', 'FastAPI Code'),
    ]
    
    model = models.ForeignKey(Model, on_delete=models.CASCADE, related_name='exports')
    format = models.CharField(max_length=20, choices=FORMAT_CHOICES)
    file_path = models.CharField(max_length=500)
    created_at = models.DateTimeField(auto_now_add=True)
    downloaded_at = models.DateTimeField(null=True, blank=True)
    
    def __str__(self):
        return f"{self.model.name} - {self.format}"

class TrainingJob(models.Model):
    STATUS_CHOICES = [
        ('queued', 'Queued'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    model = models.ForeignKey(Model, on_delete=models.CASCADE, related_name='training_jobs')
    celery_task_id = models.CharField(max_length=200, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='queued')
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    error_message = models.TextField(blank=True)
    logs = models.TextField(blank=True)
    
    def __str__(self):
        return f"Job for {self.model.name} - {self.status}"