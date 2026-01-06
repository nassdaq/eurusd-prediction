mod config;
mod data;
mod inference;
mod model;
mod training;

use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use burn_ndarray::NdArray;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tower_http::{
    cors::{Any, CorsLayer},
    services::ServeDir,
};

use config::Config;

type MyBackend = NdArray;

#[derive(Clone)]
pub struct AppState {
    model_path: Arc<String>,
    config_path: Arc<String>,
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();

    let model_dir = if args.len() > 1 {
        &args[1]
    } else {
        "models"
    };

    let port: u16 = if args.len() > 2 {
        args[2].parse().unwrap_or(3000)
    } else {
        3000
    };

    // Convert to absolute paths to ensure they work in spawned tasks
    let model_dir_path = std::path::Path::new(model_dir);
    let model_dir_abs = if model_dir_path.is_absolute() {
        model_dir_path.to_path_buf()
    } else {
        std::env::current_dir()?.join(model_dir_path)
    };

    // Try with full .bin path (some Burn versions may not auto-append)
    let model_path = model_dir_abs.join("model.bin").to_string_lossy().to_string();
    let config_path = model_dir_abs.join("config.json").to_string_lossy().to_string();

    println!("Loading configuration from {}...", config_path);
    let config = Config::load(&config_path)?;

    // Verify model file exists
    if !std::path::Path::new(&model_path).exists() {
        return Err(format!("Model file not found: {}", model_path).into());
    }

    println!("Model configuration loaded successfully!");

    // Test loading the model at startup to verify it works
    println!("Testing model load at startup...");
    use burn_ndarray::NdArrayDevice;
    use inference::Predictor;
    let test_device = NdArrayDevice::Cpu;
    match Predictor::<MyBackend>::load(&model_path, &config_path, test_device) {
        Ok(_) => println!("✓ Model loaded successfully at startup!"),
        Err(e) => {
            return Err(format!("Failed to load model at startup: {}", e).into());
        }
    }

    let state = AppState {
        model_path: Arc::new(model_path.clone()),
        config_path: Arc::new(config_path.clone()),
        config,
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/predict", post(predict_handler))
        .route("/model-info", get(model_info_handler))
        .fallback_service(ServeDir::new("frontend"))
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
    println!("\nPress Ctrl+C to stop the server\n");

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

    // Load model and make prediction
    let model_path = state.model_path.as_ref().clone();
    let config_path = state.config_path.as_ref().clone();
    let features = payload.features.clone();

    println!("Loading model from: {}", model_path);
    println!("Loading config from: {}", config_path);

    match tokio::task::spawn_blocking(move || -> Result<inference::PredictionResult, String> {
        use burn_ndarray::NdArrayDevice;
        use inference::Predictor;

        println!("Inside blocking task - model_path: {}", model_path);
        println!("Inside blocking task - config_path: {}", config_path);

        let device = NdArrayDevice::Cpu;
        let predictor = Predictor::<MyBackend>::load(&model_path, &config_path, device)
            .map_err(|e| format!("Load error: {}", e))?;
        predictor.predict(features).map_err(|e| format!("Predict error: {}", e))
    })
    .await
    {
        Ok(Ok(result)) => {
            let signal_name = if result.signal == 1 { "BUY" } else { "SELL" };
            Ok(Json(PredictResponse {
                signal: signal_name.to_string(),
                signal_value: result.signal,
                confidence: result.confidence,
                buy_probability: result.buy_prob,
                sell_probability: result.sell_prob,
            }))
        }
        Ok(Err(e)) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Prediction error: {}", e),
            }),
        )),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Task error: {}", e),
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
