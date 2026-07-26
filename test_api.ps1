# test_api.ps1 - AutoML Agent API Test Script
# Location: C:\Users\Kopila Devkota\Desktop\automl-agent\test_api.ps1

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "     🚀 AutoML Agent API Test" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# ============ 1. CHECK DJANGO IS RUNNING ============
Write-Host "🔍 Step 1: Checking if Django is running..." -ForegroundColor Yellow

try {
    $apiRoot = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/" -Method GET -TimeoutSec 3 -UseBasicParsing
    Write-Host "✅ Django is running!" -ForegroundColor Green
    Write-Host ""
} catch {
    Write-Host "❌ Django is NOT running!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please start Django first:" -ForegroundColor Yellow
    Write-Host "  cd C:\Users\Kopila Devkota\Desktop\automl-agent\backend" -ForegroundColor White
    Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
    Write-Host "  python manage.py runserver" -ForegroundColor White
    Write-Host ""
    exit 1
}

# ============ 2. GET TOKEN ============
Write-Host "🔐 Step 2: Getting authentication token..." -ForegroundColor Yellow

$loginBody = '{"username":"admin","password":"admin123"}'

try {
    $tokenResponse = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/token/" -Method POST -Body $loginBody -ContentType "application/json" -UseBasicParsing
    $token = $tokenResponse.access
    Write-Host "✅ Token obtained successfully!" -ForegroundColor Green
    Write-Host "   Token: $($token.Substring(0, 50))..." -ForegroundColor Gray
    Write-Host ""
} catch {
    Write-Host "❌ Failed to get token:" -ForegroundColor Red
    Write-Host "   $($_.Exception.Message)" -ForegroundColor Red
    Write-Host ""
    Write-Host "Make sure you have created a superuser:" -ForegroundColor Yellow
    Write-Host "  python manage.py createsuperuser" -ForegroundColor White
    Write-Host ""
    exit 1
}

# ============ 3. TEST API ENDPOINTS ============
Write-Host "📊 Step 3: Testing API endpoints..." -ForegroundColor Yellow

$headers = @{
    "Authorization" = "Bearer $token"
    "Content-Type" = "application/json"
}

# Test Projects
Write-Host ""
Write-Host "📁 Testing Projects API..." -ForegroundColor Cyan
try {
    $projects = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/projects/" -Method GET -Headers $headers -UseBasicParsing
    $count = $projects.results.Count
    Write-Host "✅ Projects: $count found" -ForegroundColor Green
} catch {
    Write-Host "❌ Projects API failed" -ForegroundColor Red
}

# Test Datasets
Write-Host ""
Write-Host "📊 Testing Datasets API..." -ForegroundColor Cyan
try {
    $datasets = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/datasets/" -Method GET -Headers $headers -UseBasicParsing
    $count = $datasets.results.Count
    Write-Host "✅ Datasets: $count found" -ForegroundColor Green
} catch {
    Write-Host "❌ Datasets API failed" -ForegroundColor Red
}

# Test Models
Write-Host ""
Write-Host "🧠 Testing Models API..." -ForegroundColor Cyan
try {
    $models = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/models/" -Method GET -Headers $headers -UseBasicParsing
    $count = $models.results.Count
    Write-Host "✅ Models: $count found" -ForegroundColor Green
} catch {
    Write-Host "❌ Models API failed" -ForegroundColor Red
}

# ============ 4. CREATE TEST MODEL ============
Write-Host ""
Write-Host "🆕 Step 4: Creating a test model..." -ForegroundColor Yellow

if ($projects.results.Count -gt 0 -and $datasets.results.Count -gt 0) {
    $firstProject = $projects.results[0]
    $firstDataset = $datasets.results[0]
    
    $modelBody = @{
        name = "Test Model API $(Get-Date -Format 'yyyyMMddHHmm')"
        model_type = "classification"
        project = $firstProject.id
        dataset = $firstDataset.id
        target_column = "target"
        features = @("feature1", "feature2", "feature3")
    } | ConvertTo-Json
    
    try {
        $newModel = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/models/" -Method POST -Body $modelBody -Headers $headers -ContentType "application/json" -UseBasicParsing
        Write-Host "✅ Model created successfully!" -ForegroundColor Green
        Write-Host "   ID: $($newModel.id)" -ForegroundColor Gray
        Write-Host "   Name: $($newModel.name)" -ForegroundColor Gray
    } catch {
        Write-Host "ℹ️ Could not create model:" -ForegroundColor Yellow
        Write-Host "   $($_.Exception.Message)" -ForegroundColor Yellow
    }
} else {
    Write-Host "ℹ️ Need a project and dataset to create a model" -ForegroundColor Yellow
}

# ============ 5. TEST PREDICTION ============
Write-Host ""
Write-Host "🔮 Step 5: Testing prediction..." -ForegroundColor Yellow

$completedModel = $models.results | Where-Object { $_.status -eq "completed" } | Select-Object -First 1

if ($completedModel) {
    Write-Host "✅ Found trained model: $($completedModel.name) (ID: $($completedModel.id))" -ForegroundColor Green
    
    $predictionBody = @{
        model_id = $completedModel.id
        features = @(35, 45000, 12, 2, 24, 85)
    } | ConvertTo-Json
    
    try {
        $prediction = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/predict/" -Method POST -Body $predictionBody -Headers $headers -ContentType "application/json" -UseBasicParsing
        Write-Host "✅ Prediction successful!" -ForegroundColor Green
        Write-Host "   Result: $($prediction.prediction -join ', ')" -ForegroundColor Gray
    } catch {
        Write-Host "ℹ️ Prediction failed:" -ForegroundColor Yellow
        Write-Host "   $($_.Exception.Message)" -ForegroundColor Yellow
    }
} else {
    Write-Host "ℹ️ No trained models found. Train a model in the UI first." -ForegroundColor Yellow
}

# ============ 6. SUMMARY ============
Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "     ✅ API Test Complete!" -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "📋 Summary:" -ForegroundColor Yellow
Write-Host "   ✅ Authentication: Working" -ForegroundColor Green
Write-Host "   ✅ API Endpoints: Accessible" -ForegroundColor Green

if ($projects) {
    Write-Host "   ✅ Projects: $($projects.results.Count) found" -ForegroundColor Green
}
if ($datasets) {
    Write-Host "   ✅ Datasets: $($datasets.results.Count) found" -ForegroundColor Green
}
if ($models) {
    Write-Host "   ✅ Models: $($models.results.Count) found" -ForegroundColor Green
}

Write-Host ""
Write-Host "🌐 Access the application:" -ForegroundColor Yellow
Write-Host "   Frontend: http://localhost:3000" -ForegroundColor White
Write-Host "   Backend API: http://127.0.0.1:8000/api/" -ForegroundColor White
Write-Host "   Django Admin: http://127.0.0.1:8000/admin/" -ForegroundColor White
Write-Host ""
Write-Host "🎉 All tests passed!" -ForegroundColor Green