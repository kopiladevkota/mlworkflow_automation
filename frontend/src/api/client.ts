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

// Auth functions
export const login = async (username: string, password: string): Promise<any> => {
    const response: AxiosResponse = await api.post('/token/', { username, password });
    localStorage.setItem('access_token', response.data.access);
    localStorage.setItem('refresh_token', response.data.refresh);
    return response.data;
};

export const logout = (): void => {
    localStorage.removeItem('access_token');
    localStorage.removeItem('refresh_token');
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
export const createDataset = (data: any): Promise<AxiosResponse> => api.post('/datasets/', data);
export const getDataset = (id: number): Promise<AxiosResponse> => api.get(`/datasets/${id}/`);
export const deleteDataset = (id: number): Promise<AxiosResponse> => api.delete(`/datasets/${id}/`);

// Model APIs
export const getModels = (): Promise<AxiosResponse> => api.get('/models/');
export const createModel = (data: any): Promise<AxiosResponse> => api.post('/models/', data);
export const getModel = (id: number): Promise<AxiosResponse> => api.get(`/models/${id}/`);
export const deleteModel = (id: number): Promise<AxiosResponse> => api.delete(`/models/${id}/`);

// Training and Prediction
export const startTraining = (modelId: number): Promise<AxiosResponse> => 
    api.post('/train/', { model_id: modelId });
export const getTrainingJobs = (): Promise<AxiosResponse> => api.get('/training-jobs/');
export const makePrediction = (modelId: number, features: number[]): Promise<AxiosResponse> => 
    api.post('/predict/', { model_id: modelId, features });

export default api;