// src/api/client.ts
import axios, { AxiosInstance, AxiosResponse } from 'axios';

const API_URL = 'http://127.0.0.1:8000/api';

const api: AxiosInstance = axios.create({
    baseURL: API_URL,
    headers: {
        'Content-Type': 'application/json',
    },
});

// Add token to requests
api.interceptors.request.use((config) => {
    const token = localStorage.getItem('access_token');
    if (token) {
        config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
});

// Handle 401 responses
api.interceptors.response.use(
    (response) => response,
    (error) => {
        if (error.response?.status === 401) {
            localStorage.removeItem('access_token');
            localStorage.removeItem('refresh_token');
            window.location.href = '/login';
        }
        return Promise.reject(error);
    }
);

// Auth functions
export const login = async (username: string, password: string): Promise<any> => {
    const response: AxiosResponse = await api.post('/token/', { username, password });
    localStorage.setItem('access_token', response.data.access);
    localStorage.setItem('refresh_token', response.data.refresh);
    return response.data;
};

export const register = async (data: {
    username: string;
    email: string;
    password: string;
    password2: string;
}): Promise<AxiosResponse> => {
    return api.post('/register/', data);
};


export const logout = (): void => {
    localStorage.removeItem('access_token');
    localStorage.removeItem('refresh_token');
    window.location.href = '/login';
};

export const isAuthenticated = (): boolean => {
    return !!localStorage.getItem('access_token');
};

// Project APIs
export const getProjects = (): Promise<AxiosResponse> => api.get('/projects/');
export const createProject = (data: { name: string; description?: string }): Promise<AxiosResponse> => 
    api.post('/projects/', data);
export const getProject = (id: number): Promise<AxiosResponse> => api.get(`/projects/${id}/`);
export const updateProject = (id: number, data: any): Promise<AxiosResponse> => 
    api.put(`/projects/${id}/`, data);
export const deleteProject = (id: number): Promise<AxiosResponse> => api.delete(`/projects/${id}/`);

// Dataset APIs
export const getDatasets = (): Promise<AxiosResponse> => api.get('/datasets/');
// src/api/client.ts - Update createDataset function

// src/api/client.ts - Replace createDataset

// frontend/src/api/client.ts - createDataset function

export const createDataset = (data: FormData): Promise<AxiosResponse> => {
    console.log('📤 createDataset called with FormData');
    
    // Log FormData contents
    for (let [key, value] of data.entries()) {
        if (value instanceof File) {
            console.log(`  ${key}: ${value.name} (${value.size} bytes)`);
        } else {
            console.log(`  ${key}: ${value}`);
        }
    }
    
    return api.post('/datasets/', data, {
        headers: {
            'Content-Type': 'multipart/form-data',
        },
    });
};
export const getDataset = (id: number): Promise<AxiosResponse> => api.get(`/datasets/${id}/`);
export const deleteDataset = (id: number): Promise<AxiosResponse> => api.delete(`/datasets/${id}/`);

// Model APIs
export const getModels = (): Promise<AxiosResponse> => api.get('/models/');
// frontend/src/api/client.ts - Update createModel

export const createModel = (data: any): Promise<AxiosResponse> => {
    console.log('📤 Creating model with data:', data);
    
    // Parse features if it's a string
    let features = data.features;
    if (typeof features === 'string') {
        features = features.split(',').map(f => f.trim()).filter(f => f);
    }
    
    const payload = {
        name: data.name,
        model_type: data.model_type,
        project: parseInt(data.project),
        dataset: parseInt(data.dataset),  // Ensure this is sent as integer
        target_column: data.target_column,
        features: features,
        status: data.status || 'pending',
    };
    
    console.log('📤 Sending payload:', payload);
    return api.post('/models/', payload);
};
export const getModel = (id: number): Promise<AxiosResponse> => api.get(`/models/${id}/`);
export const deleteModel = (id: number): Promise<AxiosResponse> => api.delete(`/models/${id}/`);

// Training and Prediction
export const startTraining = (modelId: number): Promise<AxiosResponse> => 
    api.post('/train/', { model_id: modelId });
export const getTrainingJobs = (): Promise<AxiosResponse> => api.get('/training-jobs/');
export const makePrediction = (modelId: number, features: number[]): Promise<AxiosResponse> => 
    api.post('/predict/', { model_id: modelId, features });

// ============ NEW AI-POWERED APIS ============
export const startAIPipeline = (modelId: number): Promise<AxiosResponse> => {
    console.log('Starting AI pipeline for model:', modelId);
    return api.post('/ai-pipeline/', { model_id: modelId });
};
// frontend/src/api/client.ts - Add these functions

export const downloadCSVResults = (modelId: number): Promise<Blob> => {
    return api.get(`/models/${modelId}/download-csv/`, {
        responseType: 'blob',
    }).then(response => response.data);
};

export const downloadMetricsCSV = (modelId: number): Promise<Blob> => {
    return api.get(`/models/${modelId}/download-metrics/`, {
        responseType: 'blob',
    }).then(response => response.data);
};

export const downloadImportanceCSV = (modelId: number): Promise<Blob> => {
    return api.get(`/models/${modelId}/download-importance/`, {
        responseType: 'blob',
    }).then(response => response.data);
};

export const getAIPipelineStatus = (taskId: string): Promise<AxiosResponse> => 
    api.get(`/ai-pipeline-status/${taskId}/`);
export const getLLMInsights = (modelId: number): Promise<AxiosResponse> => {
    return api.post('/llm-insights/', { model_id: modelId });
};


export default api;