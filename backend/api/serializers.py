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
    
    def validate(self, data):
        print("🔍 Validating model data:", data)
        
        # Check required fields - more lenient
        errors = {}
        
        # Name validation
        if 'name' not in data or not data['name'] or str(data['name']).strip() == '':
            errors['name'] = "Name is required"
        
        # Model type validation
        if 'model_type' not in data or not data['model_type']:
            errors['model_type'] = "Model type is required"
        elif data['model_type'] not in ['classification', 'regression', 'clustering']:
            errors['model_type'] = f"Invalid model type: {data['model_type']}"
        
        # Project validation
        project = data.get('project')
        if not project:
            errors['project'] = "Project is required"
        else:
            project_id = project.id if hasattr(project, 'id') else project
            if not Project.objects.filter(id=project_id).exists():
                errors['project'] = f"Project with ID {project_id} does not exist"
        
        # Dataset validation
        dataset = data.get('dataset')
        if not dataset:
            errors['dataset'] = "Dataset is required"
        else:
            dataset_id = dataset.id if hasattr(dataset, 'id') else dataset
            try:
                dataset_obj = Dataset.objects.get(id=dataset_id)
                if project:
                    project_id = project.id if hasattr(project, 'id') else project
                    if dataset_obj.project_id != project_id:
                        errors['dataset'] = f"Dataset '{dataset_obj.name}' does not belong to the selected project"
            except Dataset.DoesNotExist:
                errors['dataset'] = f"Dataset with ID {dataset_id} does not exist"
        
        # Target column validation
        if 'target_column' not in data or not data['target_column']:
            errors['target_column'] = "Target column is required"
        
        # Features validation
        if 'features' not in data or not data['features']:
            errors['features'] = "Features are required"
        else:
            if isinstance(data['features'], str):
                data['features'] = [f.strip() for f in data['features'].split(',') if f.strip()]
            elif not isinstance(data['features'], list):
                errors['features'] = "Features must be a list or comma-separated string"
            elif len(data['features']) == 0:
                errors['features'] = "At least one feature is required"
        
        if errors:
            print(f"❌ Validation errors: {errors}")
            raise serializers.ValidationError(errors)
        
        return data
    
    def create(self, validated_data):
        print("📊 Creating model with validated data:", validated_data)
        return super().create(validated_data)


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