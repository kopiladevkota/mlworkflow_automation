# backend/api/serializers.py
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
        fields = ['id', 'name', 'description', 'file', 'project', 'project_name', 
                  'rows', 'columns', 'uploaded_by', 'uploaded_at']
        read_only_fields = ['uploaded_by', 'uploaded_at']
    
    def validate(self, data):
        print("🔍 Validating dataset data:", data)
        if 'file' not in data or not data['file']:
            raise serializers.ValidationError({"file": "A file is required"})
        return data
    
    def create(self, validated_data):
        if 'rows' not in validated_data or validated_data['rows'] is None:
            validated_data['rows'] = 0
        if 'columns' not in validated_data or validated_data['columns'] is None:
            validated_data['columns'] = 0
        return super().create(validated_data)

class ModelSerializer(serializers.ModelSerializer):
    created_by = serializers.StringRelatedField(read_only=True)
    project_name = serializers.StringRelatedField(source='project', read_only=True)
    dataset_name = serializers.StringRelatedField(source='dataset', read_only=True)
    
    class Meta:
        model = Model
        fields = '__all__'
        read_only_fields = ['created_by', 'created_at']
    
    def validate_dataset(self, value):
        """Ensure dataset exists and belongs to the same project"""
        if not value:
            raise serializers.ValidationError("Dataset is required")
        return value
    
    def validate(self, data):
        """Validate that dataset belongs to the project"""
        project = data.get('project')
        dataset = data.get('dataset')
        
        if project and dataset:
            if dataset.project_id != project.id:
                raise serializers.ValidationError({
                    "dataset": "Dataset must belong to the selected project"
                })
        
        # Ensure features is a list
        if 'features' in data and isinstance(data['features'], str):
            data['features'] = [f.strip() for f in data['features'].split(',') if f.strip()]
        
        return data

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