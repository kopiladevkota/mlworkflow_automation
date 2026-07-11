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
    path('', include(router.urls)),
    path('train/', views.start_training, name='start_training'),
    path('predict/', views.make_prediction, name='make_prediction'),
]