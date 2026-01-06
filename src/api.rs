use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use burn_ndarray::NdArray;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tower_http::{
    cors::{Any, CorsLayer},
    services::ServeDir,
};

use crate::{
    config::Config,
    inference::{Predictor, PredictionResult as InferencePredictionResult},
};

type MyBackend = NdArray;

#[derive(Clone)]
pub struct AppState {
    predictor: Arc<Mutex<Predictor<MyBackend>>>,
    config: Config,
}

#[derive(Debug, Deserialize)]
pub struct PredictRequest {
    pub features: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct PredictResponse {
    pub signal: String,
    pub signal_value: u8,
    pub confidence: f32,
    pub buy_probability: f32,
    pub sell_probability: f32,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub model_loaded: bool,
}

#[derive(Debug, Serialize)]
pub struct ModelInfoResponse {
    pub input_features: usize,
    pub output_classes: usize,
    pub architecture: Vec<usize>,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

pub async fn start_server(model_path: String, config_path: String, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    println!("Loading model from {}...", model_path);
    println!("Loading config from {}...", config_path);

    let device = burn_ndarray::NdArrayDevice::Cpu;
    let predictor = Predictor::<MyBackend>::load(&model_path, &config_path, device)?;
    let config = Config::load(&config_path)?;

    let state = AppState {
        predictor: Arc::new(Mutex::new(predictor)),
        config,
    };

    println!("Model loaded successfully!");

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/predict", post(predict_handler))
        .route("/model-info", get(model_info_handler))
        .nest_service("/", ServeDir::new("frontend"))
        .layer(cors)
        .with_state(state);

    let addr = format!("0.0.0.0:{}", port);
    println!("\nEUR/USD Prediction API Server");
    println!("==============================");
    println!("API running at: http://localhost:{}", port);
    println!("Health check: http://localhost:{}/health", port);
    println!("Prediction endpoint: POST http://localhost:{}/predict", port);
    println!("Model info: http://localhost:{}/model-info", port);
    println!("Frontend: http://localhost:{}/", port);
    println!("\nPress Ctrl+C to stop the server");

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}

async fn health_handler(State(_state): State<AppState>) -> impl IntoResponse {
    let response = HealthResponse {
        status: "healthy".to_string(),
        model_loaded: true,
    };
    Json(response)
}

async fn predict_handler(
    State(state): State<AppState>,
    Json(payload): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, (StatusCode, Json<ErrorResponse>)> {
    if payload.features.len() != 98 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: format!(
                    "Expected 98 features, got {}. Features should include: 96 technical indicators + hour + dayOfWeek",
                    payload.features.len()
                ),
            }),
        ));
    }

    let predictor = state.predictor.lock().unwrap();
    match predictor.predict(payload.features) {
        Ok(result) => {
            let signal_name = if result.signal == 1 { "BUY" } else { "SELL" };
            Ok(Json(PredictResponse {
                signal: signal_name.to_string(),
                signal_value: result.signal,
                confidence: result.confidence,
                buy_probability: result.buy_prob,
                sell_probability: result.sell_prob,
            }))
        }
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Prediction error: {}", e),
            }),
        )),
    }
}

async fn model_info_handler(State(state): State<AppState>) -> impl IntoResponse {
    let response = ModelInfoResponse {
        input_features: state.config.model.input_size,
        output_classes: state.config.model.output_size,
        architecture: state.config.model.hidden_sizes.clone(),
    };
    Json(response)
}
