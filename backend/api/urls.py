# backend/api/urls.py
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views

router = DefaultRouter()
router.register(r'projects', views.ProjectViewSet)
router.register(r'datasets', views.DatasetViewSet)
router.register(r'models', views.ModelViewSet)
router.register(r'exports', views.ExportViewSet)
router.register(r'training-jobs', views.TrainingJobViewSet)

urlpatterns = [
    # Router URLs
    path('', include(router.urls)),
    path('register/', views.register_user, name='register_user'),
    
    # Training endpoints
    path('train/', views.start_training, name='start_training'),
    path('ai-pipeline/', views.start_ai_pipeline, name='start_ai_pipeline'),
    path('ai-pipeline-status/<str:task_id>/', views.get_ai_pipeline_status, name='ai_pipeline_status'),
    
    # Prediction endpoint
    path('predict/', views.make_prediction, name='make_prediction'),
    
    # Model download endpoints
    path('models/<int:model_id>/download/', views.download_model, name='download_model'),
    path('models/<int:model_id>/export-csv/', views.export_model_results_csv, name='export_model_csv'),
    
    # CSV export endpoints (matching frontend expectations)
    path('models/<int:model_id>/download-csv/', views.download_csv_results, name='download_csv_results'),
    path('models/<int:model_id>/download-metrics/', views.download_metrics_csv, name='download_metrics_csv'),
    path('models/<int:model_id>/download-importance/', views.download_importance_csv, name='download_importance_csv'),
]