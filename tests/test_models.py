from django.test import TestCase
from django.contrib.auth.models import User
from core.models import Project, Dataset, Model, Export, TrainingJob

class ModelTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser', password='testpass')
        self.project = Project.objects.create(
            name='Test Project',
            description='Test Description',
            created_by=self.user
        )

    def test_project_creation(self):
        self.assertEqual(self.project.name, 'Test Project')
        self.assertEqual(str(self.project), 'Test Project')

    def test_model_creation(self):
        model = Model.objects.create(
            name='Test Model',
            model_type='classification',
            project=self.project,
            target_column='target',
            features=['feature1', 'feature2'],
            created_by=self.user
        )
        self.assertEqual(model.status, 'pending')
        self.assertEqual(str(model), 'Test Model - classification')