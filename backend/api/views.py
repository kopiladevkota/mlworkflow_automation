# backend/api/views.py
from datetime import datetime
import os
import io
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from django.http import HttpResponse, FileResponse
from django.shortcuts import get_object_or_404
from django.db import models as django_models
from rest_framework import viewsets, permissions, status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.response import Response
from django.contrib.auth.models import User
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, classification_report
)

from core.models import Project, Dataset, Model, Export, TrainingJob
from .serializers import (
    ProjectSerializer, DatasetSerializer, ModelSerializer, 
    ExportSerializer, TrainingJobSerializer
)

# Import ML functions
try:
    from ml.auto_ml import train_model, predict
except ImportError as e:
    print(f"Warning: Could not import from ml.auto_ml: {e}")
    def train_model(*args, **kwargs):
        return {'success': False, 'error': 'ML module not available'}
    def predict(*args, **kwargs):
        return {'success': False, 'error': 'ML module not available'}


# ============================================================================
# VIEWSETS
# ============================================================================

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
        print("=" * 50)
        print("📊 Dataset creation data:")
        print(f"  Request data: {self.request.data}")
        print(f"  Request FILES: {self.request.FILES}")
        print("=" * 50)
        serializer.save(uploaded_by=self.request.user)


# backend/api/views.py - Update ModelViewSet

# backend/api/views.py - Update ModelViewSet

class ModelViewSet(viewsets.ModelViewSet):
    queryset = Model.objects.all()
    serializer_class = ModelSerializer
    permission_classes = [permissions.IsAuthenticated]
    
    def create(self, request, *args, **kwargs):
        print("=" * 60)
        print("🔍 MODEL CREATE DEBUG:")
        print(f"  User: {request.user}")
        print(f"  User authenticated: {request.user.is_authenticated}")
        print(f"  Data: {request.data}")
        print("=" * 60)
        
        # Ensure user is authenticated
        if not request.user.is_authenticated:
            return Response(
                {'error': 'Authentication required'},
                status=status.HTTP_401_UNAUTHORIZED
            )
        
        # Ensure user has permission
        if not request.user.is_staff and not request.user.is_superuser:
            return Response(
                {'error': 'You do not have permission to create models'},
                status=status.HTTP_403_FORBIDDEN
            )
        
        try:
            return super().create(request, *args, **kwargs)
        except Exception as e:
            print(f"❌ Error creating model: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )
    
    def perform_create(self, serializer):
        print("📊 Creating model with validated data:")
        print(f"  Validated data: {serializer.validated_data}")
        print("=" * 50)
        serializer.save(created_by=self.request.user)

class ExportViewSet(viewsets.ModelViewSet):
    queryset = Export.objects.all()
    serializer_class = ExportSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]


class TrainingJobViewSet(viewsets.ModelViewSet):
    queryset = TrainingJob.objects.all()
    serializer_class = TrainingJobSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]


# ============================================================================
# TRAINING ENDPOINTS
# ============================================================================

# backend/api/views.py - Add this at the end of the file

@api_view(['POST'])
@permission_classes([permissions.AllowAny])
def register_user(request):
    """Register a new user"""
    username = request.data.get('username')
    email = request.data.get('email')
    password = request.data.get('password')
    password2 = request.data.get('password2')
    
    # Validation
    if not username or not email or not password or not password2:
        return Response(
            {'detail': 'All fields are required'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    if password != password2:
        return Response(
            {'detail': 'Passwords do not match'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    if len(password) < 6:
        return Response(
            {'detail': 'Password must be at least 6 characters'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    # Check if user exists
    if User.objects.filter(username=username).exists():
        return Response(
            {'detail': 'Username already exists'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    if User.objects.filter(email=email).exists():
        return Response(
            {'detail': 'Email already registered'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    # Create user
    try:
        user = User.objects.create_user(
            username=username,
            email=email,
            password=password
        )
        return Response({
            'detail': 'User created successfully',
            'username': user.username,
            'email': user.email
        }, status=status.HTTP_201_CREATED)
    except Exception as e:
        return Response(
            {'detail': str(e)}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )

@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def start_training(request):
    """Start training a model (Synchronous)"""
    model_id = request.data.get('model_id')
    if not model_id:
        return Response({'error': 'model_id is required'}, status=status.HTTP_400_BAD_REQUEST)
    
    model = get_object_or_404(Model, id=model_id)
    
    if model.status == 'training':
        return Response({'error': 'Model is already training'}, status=status.HTTP_400_BAD_REQUEST)
    
    # Check if dataset exists
    dataset = model.dataset
    if not dataset:
        model.status = 'failed'
        model.save()
        return Response({'error': 'No dataset associated with this model'}, status=status.HTTP_400_BAD_REQUEST)
    
    if not dataset.file:
        model.status = 'failed'
        model.save()
        return Response({'error': 'Dataset file not found'}, status=status.HTTP_400_BAD_REQUEST)
    
    # Check if file exists
    if not Path(dataset.file.path).exists():
        model.status = 'failed'
        model.save()
        return Response({'error': f'Dataset file not found: {dataset.file.path}'}, status=status.HTTP_400_BAD_REQUEST)
    
    model.status = 'training'
    model.save()
    
    try:
        result = train_model(
            model_id=model_id,
            dataset_path=dataset.file.path,
            target_column=model.target_column,
            model_type=model.model_type
        )
        
        if result.get('success', False):
            model.status = 'completed'
            model.accuracy = result.get('accuracy', 0)
            model.precision = result.get('precision')
            model.recall = result.get('recall')
            model.f1_score = result.get('f1_score')
            model.file_path = result.get('model_path', '')
            model.training_time = result.get('training_time', 0)
            model.metrics = result.get('metrics', {})
        else:
            model.status = 'failed'
        model.save()
        
        return Response({
            'status': model.status,
            'result': result,
            'model_id': model_id
        })
    except Exception as e:
        model.status = 'failed'
        model.save()
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)



@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def start_ai_pipeline(request):
    """Start AI-powered pipeline (Synchronous)"""
    model_id = request.data.get('model_id')
    if not model_id:
        return Response({'error': 'model_id is required'}, status=status.HTTP_400_BAD_REQUEST)
    
    model = get_object_or_404(Model, id=model_id)
    
    if model.status == 'training':
        return Response({'error': 'Model is already training'}, status=status.HTTP_400_BAD_REQUEST)
    
    # Check if dataset exists
    dataset = model.dataset
    if not dataset:
        model.status = 'failed'
        model.save()
        return Response({'error': 'No dataset associated with this model'}, status=status.HTTP_400_BAD_REQUEST)
    
    if not dataset.file:
        model.status = 'failed'
        model.save()
        return Response({'error': 'Dataset file not found'}, status=status.HTTP_400_BAD_REQUEST)
    
    # Check if file exists
    if not Path(dataset.file.path).exists():
        model.status = 'failed'
        model.save()
        return Response({'error': f'Dataset file not found: {dataset.file.path}'}, status=status.HTTP_400_BAD_REQUEST)
    
    model.status = 'training'
    model.save()
    
    try:
        from ml.ai_agent import AIAgent
        
        agent = AIAgent()
        report = agent.run(
            dataset_path=dataset.file.path,
            target_col=model.target_column
        )
        
        evaluation = report.get('evaluation', {})
        model.status = 'completed'
        model.accuracy = evaluation.get('accuracy', 0)
        model.precision = evaluation.get('precision')
        model.recall = evaluation.get('recall')
        model.f1_score = evaluation.get('f1_score')
        model.metrics = evaluation
        model.hyperparameters = report.get('hyperparameter_tuning', {}).get('best_params', {})
        model.save()
        
        return Response({
            'status': 'completed',
            'report': report,
            'model_id': model_id
        })
    except Exception as e:
        model.status = 'failed'
        model.save()
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def get_ai_pipeline_status(request, task_id):
    """Check AI pipeline status (Synchronous - always completed)"""
    return Response({
        'status': 'completed',
        'message': 'AI pipeline completed successfully',
        'task_id': task_id
    })


# ============================================================================
# PREDICTION ENDPOINTS
# ============================================================================

@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def make_prediction(request):
    """Make a prediction using a trained model"""
    model_id = request.data.get('model_id')
    features = request.data.get('features')
    
    if not model_id:
        return Response(
            {'error': 'model_id is required'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    if not features:
        return Response(
            {'error': 'features are required'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    if not isinstance(features, list):
        return Response(
            {'error': 'features must be a list of numbers'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    try:
        result = predict(model_id, features)
        return Response(result)
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ============================================================================
# EXPORT / DOWNLOAD ENDPOINTS
# ============================================================================

@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def download_model(request, model_id):
    """Download trained model file (.pkl)"""
    model = get_object_or_404(Model, id=model_id)
    
    if model.status != 'completed':
        return Response({'error': 'Model not trained yet'}, status=status.HTTP_400_BAD_REQUEST)
    
    if not model.file_path:
        return Response({'error': 'Model file path not found'}, status=status.HTTP_404_NOT_FOUND)
    
    if not os.path.exists(model.file_path):
        return Response({'error': 'Model file not found on disk'}, status=status.HTTP_404_NOT_FOUND)
    
    response = FileResponse(
        open(model.file_path, 'rb'),
        as_attachment=True,
        filename=f'{model.name}_{model.id}.pkl'
    )
    return response


@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def download_csv_results(request, model_id):
    """Download the CSV results file for a trained model"""
    model = get_object_or_404(Model, id=model_id)
    
    if model.status != 'completed':
        return Response({'error': 'Model not trained yet'}, status=status.HTTP_400_BAD_REQUEST)
    
    # Check for CSV file in exports/csv directory
    csv_path = Path(f'exports/csv/model_{model_id}_results.csv')
    
    if not csv_path.exists():
        return Response({'error': 'CSV file not found. Train the model first.'}, status=status.HTTP_404_NOT_FOUND)
    
    response = FileResponse(
        open(csv_path, 'rb'),
        as_attachment=True,
        filename=f'model_{model_id}_results.csv'
    )
    return response


@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def download_metrics_csv(request, model_id):
    """Download the metrics CSV file for a trained model"""
    model = get_object_or_404(Model, id=model_id)
    
    if model.status != 'completed':
        return Response({'error': 'Model not trained yet'}, status=status.HTTP_400_BAD_REQUEST)
    
    csv_path = Path(f'exports/csv/model_{model_id}_metrics.csv')
    
    if not csv_path.exists():
        return Response({'error': 'Metrics CSV file not found'}, status=status.HTTP_404_NOT_FOUND)
    
    response = FileResponse(
        open(csv_path, 'rb'),
        as_attachment=True,
        filename=f'model_{model_id}_metrics.csv'
    )
    return response


@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def download_importance_csv(request, model_id):
    """Download the feature importance CSV file for a trained model"""
    model = get_object_or_404(Model, id=model_id)
    
    if model.status != 'completed':
        return Response({'error': 'Model not trained yet'}, status=status.HTTP_400_BAD_REQUEST)
    
    csv_path = Path(f'exports/csv/model_{model_id}_importance.csv')
    
    if not csv_path.exists():
        return Response({'error': 'Feature importance CSV file not found'}, status=status.HTTP_404_NOT_FOUND)
    
    response = FileResponse(
        open(csv_path, 'rb'),
        as_attachment=True,
        filename=f'model_{model_id}_importance.csv'
    )
    return response


@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def export_model_results_csv(request, model_id):
    """
    Export model training results as Excel with multiple sheets:
    - Predictions: Original data + predicted values
    - Feature Importance: Feature importance scores
    - Metrics: All model metrics
    - Model Info: Model details
    """
    model = get_object_or_404(Model, id=model_id)
    
    if model.status != 'completed':
        return Response({'error': 'Model not trained yet'}, status=status.HTTP_400_BAD_REQUEST)
    
    try:
        # Load the trained model
        if not model.file_path or not os.path.exists(model.file_path):
            return Response({'error': 'Model file not found'}, status=status.HTTP_404_NOT_FOUND)
        
        model_obj = joblib.load(model.file_path)
        
        # Load the dataset
        if not model.dataset or not model.dataset.file:
            return Response({'error': 'Dataset not found'}, status=status.HTTP_404_NOT_FOUND)
        
        if not os.path.exists(model.dataset.file.path):
            return Response({'error': 'Dataset file not found'}, status=status.HTTP_404_NOT_FOUND)
        
        df = pd.read_csv(model.dataset.file.path)
        
        # Prepare features
        X = df[model.features].copy()
        y = df[model.target_column].copy()
        
        # Handle categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            X[col] = X[col].astype('category').cat.codes
        X = X.fillna(X.mean())
        
        # Make predictions
        y_pred = model_obj.predict(X)
        
        # Calculate metrics
        if model.model_type == 'classification':
            # Ensure y is numeric for metrics
            y_numeric = y
            if y.dtype == 'object':
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y_numeric = le.fit_transform(y)
                # Convert predictions back to original labels if needed
                y_pred_labels = le.inverse_transform(y_pred.astype(int))
            else:
                y_numeric = y
                y_pred_labels = y_pred
            
            metrics = {
                'accuracy': float(accuracy_score(y_numeric, y_pred)),
                'precision': float(precision_score(y_numeric, y_pred, average='weighted', zero_division=0)),
                'recall': float(recall_score(y_numeric, y_pred, average='weighted', zero_division=0)),
                'f1_score': float(f1_score(y_numeric, y_pred, average='weighted', zero_division=0)),
            }
            
            # Update model with metrics
            model.accuracy = metrics['accuracy']
            model.precision = metrics['precision']
            model.recall = metrics['recall']
            model.f1_score = metrics['f1_score']
            model.save()
            
        else:  # regression
            metrics = {
                'r2_score': float(r2_score(y, y_pred)),
                'mse': float(mean_squared_error(y, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y, y_pred))),
            }
            model.accuracy = metrics['r2_score']
            model.save()
        
        # Feature importance
        feature_importance = {}
        if hasattr(model_obj, 'feature_importances_'):
            for feat, imp in zip(model.features, model_obj.feature_importances_):
                feature_importance[feat] = float(imp)
        
        # Create results DataFrame
        results_df = df.copy()
        results_df['predicted'] = y_pred
        
        # Add probability if available
        if hasattr(model_obj, 'predict_proba'):
            try:
                proba = model_obj.predict_proba(X)
                for i in range(proba.shape[1]):
                    results_df[f'prob_class_{i}'] = proba[:, i]
            except:
                pass
        
        # Create feature importance DataFrame
        if feature_importance:
            importance_df = pd.DataFrame([
                {'feature': k, 'importance': v} for k, v in feature_importance.items()
            ]).sort_values('importance', ascending=False)
        else:
            importance_df = pd.DataFrame({'feature': ['N/A'], 'importance': [0]})
        
        # Create metrics DataFrame
        metrics_df = pd.DataFrame([
            {'metric': k, 'value': v} for k, v in metrics.items()
        ])
        
        # Create model info DataFrame
        info_df = pd.DataFrame([
            ['Model Name', model.name],
            ['Model ID', model.id],
            ['Model Type', model.model_type],
            ['Problem Type', model.model_type],
            ['Target Column', model.target_column],
            ['Features', ', '.join(model.features)],
            ['Training Time', f"{model.training_time:.2f}s" if model.training_time else 'N/A'],
            ['Created At', model.created_at.strftime('%Y-%m-%d %H:%M:%S') if model.created_at else 'N/A'],
            ['Created By', model.created_by.username if model.created_by else 'N/A'],
            ['Dataset', model.dataset.name if model.dataset else 'N/A'],
            ['Project', model.project.name if model.project else 'N/A'],
        ])
        
        # Write to Excel with multiple sheets
        output = io.BytesIO()
        try:
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                results_df.to_excel(writer, sheet_name='Predictions', index=False)
                importance_df.to_excel(writer, sheet_name='Feature Importance', index=False)
                metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
                info_df.to_excel(writer, sheet_name='Model Info', index=False, header=False)
                
                # Auto-adjust column widths
                for sheet_name in writer.sheets:
                    worksheet = writer.sheets[sheet_name]
                    for column in worksheet.columns:
                        max_length = 0
                        column_letter = column[0].column_letter
                        for cell in column:
                            try:
                                if len(str(cell.value)) > max_length:
                                    max_length = len(str(cell.value))
                            except:
                                pass
                        adjusted_width = min(max_length + 2, 50)
                        worksheet.column_dimensions[column_letter].width = adjusted_width
        except Exception as e:
            print(f"Excel write error: {e}")
            # Fallback to CSV if Excel fails
            output = io.StringIO()
            results_df.to_csv(output, index=False)
            response = HttpResponse(
                output.getvalue(),
                content_type='text/csv'
            )
            response['Content-Disposition'] = f'attachment; filename="model_{model_id}_results.csv"'
            return response
        
        output.seek(0)
        
        response = HttpResponse(
            output,
            content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        response['Content-Disposition'] = f'attachment; filename="model_{model_id}_results.xlsx"'
        return response
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)