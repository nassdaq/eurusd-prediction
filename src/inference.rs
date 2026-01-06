use burn::{
    module::Module,
    record::{CompactRecorder, Recorder},
    tensor::{backend::Backend, Tensor},
};

use crate::{config::Config, model::PredictionModel};

pub struct Predictor<B: Backend> {
    model: PredictionModel<B>,
    config: Config,
    device: B::Device,
}

#[derive(Debug, Clone)]
pub struct PredictionResult {
    pub signal: u8,         // 0 = Sell, 1 = Buy
    pub confidence: f32,    // Probability of the predicted class
    pub buy_prob: f32,      // Probability of Buy
    pub sell_prob: f32,     // Probability of Sell
}

impl<B: Backend> Predictor<B> {
    pub fn load(model_path: &str, config_path: &str, device: B::Device) -> Result<Self, Box<dyn std::error::Error>> {
        println!("Loading config from: {}", config_path);
        let config = Config::load(config_path)
            .map_err(|e| format!("Failed to load config: {}", e))?;

        println!("Config loaded successfully");
        println!("Creating CompactRecorder...");
        let recorder = CompactRecorder::new();

        println!("Loading model record from: {}", model_path);
        let record = recorder
            .load(model_path.into(), &device)
            .map_err(|e| {
                let err_msg = format!("Failed to load model from '{}': {}", model_path, e);
                println!("Error: {}", err_msg);
                Box::new(std::io::Error::new(std::io::ErrorKind::Other, err_msg))
            })?;

        println!("Model record loaded, creating model...");
        let model = PredictionModel::new(&config.model, &device)
            .load_record(record);

        println!("Model created successfully");
        Ok(Self {
            model,
            config,
            device,
        })
    }

    pub fn predict(&self, features: Vec<f64>) -> Result<PredictionResult, Box<dyn std::error::Error>> {
        if features.len() != 98 {
            return Err(format!(
                "Expected 98 features, got {}",
                features.len()
            )
            .into());
        }

        // Normalize features
        let normalized = if let Some(ref stats) = self.config.normalization {
            stats.normalize(&features)
        } else {
            return Err("No normalization statistics found in config".into());
        };

        // Convert to tensor
        let input = Tensor::<B, 1>::from_floats(normalized.as_slice(), &self.device).reshape([1, 98]);

        // Forward pass
        let output = self.model.forward(input);
        let output_data = output.to_data();
        let probs = output_data.as_slice::<f32>().unwrap();

        let sell_prob = probs[0];
        let buy_prob = probs[1];

        let signal = if buy_prob > sell_prob { 1 } else { 0 };
        let confidence = if signal == 1 { buy_prob } else { sell_prob };

        Ok(PredictionResult {
            signal,
            confidence,
            buy_prob,
            sell_prob,
        })
    }

    pub fn predict_batch(&self, batch_features: Vec<Vec<f64>>) -> Result<Vec<PredictionResult>, Box<dyn std::error::Error>> {
        batch_features
            .into_iter()
            .map(|features| self.predict(features))
            .collect()
    }
}

impl PredictionResult {
    pub fn to_string(&self) -> String {
        let signal_name = if self.signal == 1 { "BUY" } else { "SELL" };
        format!(
            "Signal: {} (confidence: {:.2}%) | Buy: {:.2}%, Sell: {:.2}%",
            signal_name,
            self.confidence * 100.0,
            self.buy_prob * 100.0,
            self.sell_prob * 100.0
        )
    }
}
