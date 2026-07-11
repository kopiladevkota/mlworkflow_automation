from rest_framework import viewsets, permissions, status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.response import Response
from django.shortcuts import get_object_or_404
from core.models import Project, Dataset, Model, Export, TrainingJob
from .serializers import (
    ProjectSerializer, DatasetSerializer, ModelSerializer, 
    ExportSerializer, TrainingJobSerializer
)
from ml.auto_ml import train_model, predict

class ProjectViewSet(viewsets.ModelViewSet):
    queryset = Project.objects.all()
    serializer_class = ProjectSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]
    
    def perform_create(self, serializer):
        serializer.save(created_by=self.request.user)

class DatasetViewSet(viewsets.ModelViewSet):
    queryset = Dataset.objects.all()
    serializer_class = DatasetSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]
    
    def perform_create(self, serializer):
        serializer.save(uploaded_by=self.request.user)

class ModelViewSet(viewsets.ModelViewSet):
    queryset = Model.objects.all()
    serializer_class = ModelSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]
    
    def perform_create(self, serializer):
        serializer.save(created_by=self.request.user)

class ExportViewSet(viewsets.ModelViewSet):
    queryset = Export.objects.all()
    serializer_class = ExportSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

class TrainingJobViewSet(viewsets.ModelViewSet):
    queryset = TrainingJob.objects.all()
    serializer_class = TrainingJobSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def start_training(request):
    """Start training a model"""
    model_id = request.data.get('model_id')
    if not model_id:
        return Response({'error': 'model_id is required'}, status=status.HTTP_400_BAD_REQUEST)
    
    model = get_object_or_404(Model, id=model_id)
    
    # Start training asynchronously
    try:
        from services.tasks import run_training
        task = run_training.delay(model_id)
        return Response({'task_id': task.id, 'status': 'started'}, status=status.HTTP_202_ACCEPTED)
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def make_prediction(request):
    """Make a prediction using a trained model"""
    model_id = request.data.get('model_id')
    features = request.data.get('features')
    
    if not model_id or not features:
        return Response(
            {'error': 'model_id and features are required'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    try:
        result = predict(model_id, features)
        return Response(result)
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)