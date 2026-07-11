from rest_framework import serializers
from core.models import Project, Dataset, Model, Export, TrainingJob

class ProjectSerializer(serializers.ModelSerializer):
    created_by = serializers.StringRelatedField(read_only=True)
    model_count = serializers.SerializerMethodField()
    
    class Meta:
        model = Project
        fields = '__all__'
        read_only_fields = ['created_by', 'created_at', 'updated_at']
    
    def get_model_count(self, obj):
        return obj.models.count()

class DatasetSerializer(serializers.ModelSerializer):
    uploaded_by = serializers.StringRelatedField(read_only=True)
    project_name = serializers.StringRelatedField(source='project', read_only=True)
    
    class Meta:
        model = Dataset
        fields = '__all__'
        read_only_fields = ['uploaded_by', 'uploaded_at']

class ModelSerializer(serializers.ModelSerializer):
    created_by = serializers.StringRelatedField(read_only=True)
    project_name = serializers.StringRelatedField(source='project', read_only=True)
    dataset_name = serializers.StringRelatedField(source='dataset', read_only=True)
    
    class Meta:
        model = Model
        fields = '__all__'
        read_only_fields = ['created_by', 'created_at']

class ExportSerializer(serializers.ModelSerializer):
    model_name = serializers.StringRelatedField(source='model', read_only=True)
    
    class Meta:
        model = Export
        fields = '__all__'

class TrainingJobSerializer(serializers.ModelSerializer):
    model_name = serializers.StringRelatedField(source='model', read_only=True)
    
    class Meta:
        model = TrainingJob
        fields = '__all__'