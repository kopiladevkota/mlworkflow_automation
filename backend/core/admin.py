from django.contrib import admin
from .models import Project, Dataset, Model, Export, TrainingJob

@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ('name', 'created_by', 'created_at', 'is_active')
    search_fields = ('name', 'description')
    list_filter = ('is_active', 'created_at')

@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ('name', 'project', 'rows', 'columns', 'uploaded_at')
    search_fields = ('name', 'description')
    list_filter = ('project', 'uploaded_at')

@admin.register(Model)
class ModelAdmin(admin.ModelAdmin):
    list_display = ('name', 'model_type', 'project', 'status', 'accuracy', 'created_at')
    search_fields = ('name',)
    list_filter = ('model_type', 'status', 'created_at')

@admin.register(Export)
class ExportAdmin(admin.ModelAdmin):
    list_display = ('model', 'format', 'created_at')
    list_filter = ('format', 'created_at')

@admin.register(TrainingJob)
class TrainingJobAdmin(admin.ModelAdmin):
    list_display = ('model', 'status', 'started_at', 'completed_at')
    list_filter = ('status', 'started_at')