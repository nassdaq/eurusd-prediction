use burn::{
    data::dataset::Dataset,
    module::{AutodiffModule, Module},
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::ElementConversion,
    record::{CompactRecorder, Recorder},
    tensor::{backend::AutodiffBackend, Int, Tensor},
};
use rand::seq::SliceRandom;

use crate::{
    config::{Config, TrainingConfig},
    data::EurusdDataset,
    model::PredictionModel,
};

#[derive(Debug, Clone)]
pub struct Metrics {
    pub accuracy: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1_score: f64,
    pub loss: f64,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            accuracy: 0.0,
            precision: 0.0,
            recall: 0.0,
            f1_score: 0.0,
            loss: 0.0,
        }
    }

    pub fn compute(predictions: &[usize], targets: &[usize]) -> Self {
        let total = predictions.len();
        let mut correct = 0;
        let mut true_positives = 0;
        let mut false_positives = 0;
        let mut false_negatives = 0;

        for (pred, target) in predictions.iter().zip(targets.iter()) {
            if pred == target {
                correct += 1;
            }
            if *pred == 1 && *target == 1 {
                true_positives += 1;
            }
            if *pred == 1 && *target == 0 {
                false_positives += 1;
            }
            if *pred == 0 && *target == 1 {
                false_negatives += 1;
            }
        }

        let accuracy = correct as f64 / total as f64;

        let precision = if true_positives + false_positives > 0 {
            true_positives as f64 / (true_positives + false_positives) as f64
        } else {
            0.0
        };

        let recall = if true_positives + false_negatives > 0 {
            true_positives as f64 / (true_positives + false_negatives) as f64
        } else {
            0.0
        };

        let f1_score = if precision + recall > 0.0 {
            2.0 * (precision * recall) / (precision + recall)
        } else {
            0.0
        };

        Self {
            accuracy,
            precision,
            recall,
            f1_score,
            loss: 0.0,
        }
    }
}

pub struct Trainer<B: AutodiffBackend> {
    model: PredictionModel<B>,
    learning_rate: f64,
    device: B::Device,
}

impl<B: AutodiffBackend> Trainer<B> {
    pub fn new(config: &Config, device: B::Device) -> Self {
        let model = PredictionModel::new(&config.model, &device);
        let learning_rate = config.training.learning_rate;

        Self {
            model,
            learning_rate,
            device,
        }
    }

    pub fn train(
        mut self,
        train_dataset: EurusdDataset,
        val_dataset: EurusdDataset,
        config: &TrainingConfig,
    ) -> (PredictionModel<B::InnerBackend>, Metrics) {
        let mut optim = AdamConfig::new().init();
        let mut best_val_accuracy = 0.0;
        let mut best_model = self.model.clone().valid();

        for epoch in 1..=config.epochs {
            // Training phase
            let train_metrics = self.train_epoch(&train_dataset, &mut optim, config);

            // Validation phase
            let val_metrics = self.validate(&val_dataset, config);

            println!(
                "Epoch {}/{} - Train Loss: {:.4}, Train Acc: {:.4}, Val Acc: {:.4}, Val F1: {:.4}",
                epoch, config.epochs, train_metrics.loss, train_metrics.accuracy, val_metrics.accuracy, val_metrics.f1_score
            );

            // Save best model
            if val_metrics.accuracy > best_val_accuracy {
                best_val_accuracy = val_metrics.accuracy;
                best_model = self.model.clone().valid();
                println!("  New best model! Val Accuracy: {:.4}", best_val_accuracy);
            }
        }

        let final_metrics = Metrics {
            accuracy: best_val_accuracy,
            precision: 0.0,
            recall: 0.0,
            f1_score: 0.0,
            loss: 0.0,
        };

        (best_model, final_metrics)
    }

    fn train_epoch(
        &mut self,
        dataset: &EurusdDataset,
        optim: &mut impl Optimizer<PredictionModel<B>, B>,
        config: &TrainingConfig,
    ) -> Metrics {
        let mut indices: Vec<usize> = (0..dataset.len()).collect();
        let mut rng = rand::thread_rng();
        indices.shuffle(&mut rng);

        let mut total_loss = 0.0;
        let mut num_batches = 0;
        let mut all_predictions = Vec::new();
        let mut all_targets = Vec::new();

        for batch_start in (0..dataset.len()).step_by(config.batch_size) {
            let batch_end = (batch_start + config.batch_size).min(dataset.len());
            let batch_indices = &indices[batch_start..batch_end];

            // Create batch
            let mut features_data = Vec::new();
            let mut targets_data = Vec::new();

            for &idx in batch_indices {
                if let Some(record) = dataset.get(idx) {
                    features_data.extend(record.to_features());
                    targets_data.push(record.get_label() as i64);
                }
            }

            let batch_size = batch_indices.len();

            // Create 2D tensor for features
            let features = Tensor::<B, 1>::from_floats(features_data.as_slice(), &self.device)
                .reshape([batch_size, 98]);

            // Create 1D tensor for targets
            let targets = Tensor::<B, 1, Int>::from_ints(targets_data.as_slice(), &self.device);

            let output = self.model.forward(features.clone());
            let loss = CrossEntropyLossConfig::new()
                .init(&self.device)
                .forward(output.clone(), targets.clone());

            let grads = GradientsParams::from_grads(loss.backward(), &self.model);
            self.model = optim.step(self.learning_rate, self.model.clone(), grads);

            let loss_val = loss.into_scalar().elem::<f32>();
            total_loss += loss_val as f64;
            num_batches += 1;

            let predictions = output.argmax(1);
            let pred_data = predictions.to_data();
            let target_data = targets.to_data();

            for i in 0..batch_size {
                all_predictions.push(pred_data.as_slice::<i64>().unwrap()[i] as usize);
                all_targets.push(target_data.as_slice::<i64>().unwrap()[i] as usize);
            }
        }

        let mut metrics = Metrics::compute(&all_predictions, &all_targets);
        metrics.loss = total_loss / num_batches as f64;
        metrics
    }

    fn validate(&self, dataset: &EurusdDataset, config: &TrainingConfig) -> Metrics {
        let mut all_predictions = Vec::new();
        let mut all_targets = Vec::new();

        for batch_start in (0..dataset.len()).step_by(config.batch_size) {
            let batch_end = (batch_start + config.batch_size).min(dataset.len());

            // Create batch
            let mut features_data = Vec::new();
            let mut targets_data = Vec::new();

            for idx in batch_start..batch_end {
                if let Some(record) = dataset.get(idx) {
                    features_data.extend(record.to_features());
                    targets_data.push(record.get_label() as i64);
                }
            }

            let batch_size = batch_end - batch_start;

            // Create 2D tensor for features
            let features = Tensor::<B, 1>::from_floats(features_data.as_slice(), &self.device)
                .reshape([batch_size, 98]);

            // Use inner() to get the inner backend for validation
            let features_inner = features.inner();
            let output = self.model.valid().forward(features_inner);
            let predictions = output.argmax(1);

            let pred_data = predictions.to_data();

            for i in 0..batch_size {
                all_predictions.push(pred_data.as_slice::<i64>().unwrap()[i] as usize);
                all_targets.push(targets_data[i] as usize);
            }
        }

        Metrics::compute(&all_predictions, &all_targets)
    }

    pub fn save_model(
        model: &PredictionModel<B::InnerBackend>,
        path: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let recorder = CompactRecorder::new();
        recorder
            .record(model.clone().into_record(), path.into())
            .map_err(|e| Box::new(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;
        Ok(())
    }
}
