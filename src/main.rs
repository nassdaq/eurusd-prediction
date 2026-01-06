mod config;
mod data;
mod inference;
mod model;
mod training;

use burn_ndarray::{NdArray, NdArrayDevice};
use burn::backend::Autodiff;
use config::{Config, TrainingConfig};
use data::EurusdDataset;
use inference::Predictor;
use std::env;
use std::error::Error;
use training::{Metrics, Trainer};

type MyBackend = NdArray;
type MyAutodiffBackend = Autodiff<MyBackend>;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    let command = &args[1];

    match command.as_str() {
        "train" => train_command(&args[2..])?,
        "predict" => predict_command(&args[2..])?,
        "evaluate" => evaluate_command(&args[2..])?,
        _ => {
            println!("Unknown command: {}", command);
            print_usage();
        }
    }

    Ok(())
}

fn print_usage() {
    println!("EUR/USD Prediction Model - CLI");
    println!();
    println!("Usage:");
    println!("  cargo run --bin eurusd-cli -- train --data <csv_path> [--output <model_dir>]");
    println!("  cargo run --bin eurusd-cli -- predict --model <model_dir> --features <feature1,feature2,...>");
    println!("  cargo run --bin eurusd-cli -- evaluate --model <model_dir> --data <csv_path>");
    println!();
    println!("Commands:");
    println!("  train      Train a new model on the dataset");
    println!("  predict    Make a prediction using a trained model");
    println!("  evaluate   Evaluate model performance on test data");
    println!();
    println!("To start the API server:");
    println!("  cargo run --bin eurusd-server --features server --release");
}

fn train_command(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut data_path = String::from("dataset01_eurusd4h.csv");
    let mut output_dir = String::from("models");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => {
                if i + 1 < args.len() {
                    data_path = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Missing value for --data".into());
                }
            }
            "--output" => {
                if i + 1 < args.len() {
                    output_dir = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Missing value for --output".into());
                }
            }
            _ => {
                return Err(format!("Unknown argument: {}", args[i]).into());
            }
        }
    }

    println!("Loading dataset from {}...", data_path);
    let mut dataset = EurusdDataset::from_csv(&data_path)?;

    println!("Normalizing data...");
    dataset.normalize();

    println!("Shuffling data...");
    dataset.shuffle(42);

    let training_config = TrainingConfig::default();
    let (train_dataset, val_dataset, test_dataset) =
        dataset.split(training_config.train_split, training_config.val_split);

    let mut config = Config::default();
    config.normalization = dataset.stats.clone();

    println!("Creating model...");
    let device = NdArrayDevice::Cpu;
    let trainer = Trainer::<MyAutodiffBackend>::new(&config, device);

    println!("Starting training...");
    println!("Epochs: {}", training_config.epochs);
    println!("Batch size: {}", training_config.batch_size);
    println!("Learning rate: {}", training_config.learning_rate);
    println!();

    let (trained_model, metrics) = trainer.train(train_dataset, val_dataset, &training_config);

    println!();
    println!("Training completed!");
    println!("Best validation accuracy: {:.4}", metrics.accuracy);

    // Create output directory
    std::fs::create_dir_all(&output_dir)?;

    // Save model
    let model_path = format!("{}/model.bin", output_dir);
    println!("Saving model to {}...", model_path);
    Trainer::<MyAutodiffBackend>::save_model(&trained_model, &model_path)?;

    // Save config
    let config_path = format!("{}/config.json", output_dir);
    println!("Saving config to {}...", config_path);
    config.save(&config_path)?;

    // Evaluate on test set
    println!();
    println!("Evaluating on test set...");
    let test_metrics = evaluate_dataset(&trained_model, &test_dataset, &training_config)?;
    println!(
        "Test Metrics - Acc: {:.4}, Precision: {:.4}, Recall: {:.4}, F1: {:.4}",
        test_metrics.accuracy, test_metrics.precision, test_metrics.recall, test_metrics.f1_score
    );

    println!();
    println!("Model saved successfully!");
    println!("Use 'cargo run -- predict --model {} --features <features>' to make predictions", output_dir);

    Ok(())
}

fn predict_command(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut model_dir = String::from("models");
    let mut features_str = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if i + 1 < args.len() {
                    model_dir = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Missing value for --model".into());
                }
            }
            "--features" => {
                if i + 1 < args.len() {
                    features_str = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Missing value for --features".into());
                }
            }
            _ => {
                return Err(format!("Unknown argument: {}", args[i]).into());
            }
        }
    }

    if features_str.is_empty() {
        return Err("Missing --features argument".into());
    }

    let model_path = format!("{}/model.bin", model_dir);
    let config_path = format!("{}/config.json", model_dir);

    println!("Loading model from {}...", model_dir);
    let device = NdArrayDevice::Cpu;
    let predictor = Predictor::<MyBackend>::load(&model_path, &config_path, device)?;

    // Parse features
    let features: Result<Vec<f64>, _> = features_str
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect();

    let features = features.map_err(|e| format!("Failed to parse features: {}", e))?;

    if features.len() != 98 {
        return Err(format!(
            "Expected 98 features, got {}. Make sure to include all 96 indicators + hour + dayOfWeek",
            features.len()
        )
        .into());
    }

    println!("Making prediction...");
    let result = predictor.predict(features)?;

    println!();
    println!("Prediction Result:");
    println!("{}", result.to_string());

    Ok(())
}

fn evaluate_command(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut model_dir = String::from("models");
    let mut data_path = String::from("dataset01_eurusd4h.csv");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if i + 1 < args.len() {
                    model_dir = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Missing value for --model".into());
                }
            }
            "--data" => {
                if i + 1 < args.len() {
                    data_path = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Missing value for --data".into());
                }
            }
            _ => {
                return Err(format!("Unknown argument: {}", args[i]).into());
            }
        }
    }

    let model_path = format!("{}/model.bin", model_dir);
    let config_path = format!("{}/config.json", model_dir);

    println!("Loading model from {}...", model_dir);
    let device = NdArrayDevice::Cpu;
    let predictor = Predictor::<MyBackend>::load(&model_path, &config_path, device)?;

    println!("Loading dataset from {}...", data_path);
    let config = Config::load(&config_path)?;
    let dataset = EurusdDataset::from_csv(&data_path)?;

    println!("Evaluating model...");
    let mut predictions = Vec::new();
    let mut targets = Vec::new();

    for record in &dataset.records {
        let features = if let Some(ref stats) = config.normalization {
            stats.normalize(&record.to_features())
        } else {
            record.to_features()
        };

        let result = predictor.predict(features)?;
        predictions.push(result.signal as usize);
        targets.push(record.get_label());
    }

    let metrics = Metrics::compute(&predictions, &targets);

    println!();
    println!("Evaluation Results:");
    println!("  Accuracy:  {:.4} ({:.2}%)", metrics.accuracy, metrics.accuracy * 100.0);
    println!("  Precision: {:.4} ({:.2}%)", metrics.precision, metrics.precision * 100.0);
    println!("  Recall:    {:.4} ({:.2}%)", metrics.recall, metrics.recall * 100.0);
    println!("  F1 Score:  {:.4} ({:.2}%)", metrics.f1_score, metrics.f1_score * 100.0);

    Ok(())
}

fn evaluate_dataset(
    model: &crate::model::PredictionModel<MyBackend>,
    dataset: &EurusdDataset,
    _config: &TrainingConfig,
) -> Result<Metrics, Box<dyn Error>> {
    let device = NdArrayDevice::Cpu;
    let mut predictions = Vec::new();
    let mut targets = Vec::new();

    use burn::tensor::Tensor;

    for record in &dataset.records {
        let features = record.to_features();
        let input = Tensor::<MyBackend, 1>::from_floats(features.as_slice(), &device).reshape([1, 98]);

        let output = model.forward(input);
        let prediction = output.argmax(1);
        let pred_data = prediction.to_data();
        let pred_val = pred_data.as_slice::<i64>().unwrap()[0] as usize;

        predictions.push(pred_val);
        targets.push(record.get_label());
    }

    Ok(Metrics::compute(&predictions, &targets))
}
