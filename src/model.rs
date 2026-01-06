use burn::{
    module::Module,
    nn::{Dropout, DropoutConfig, Linear, LinearConfig},
    tensor::{backend::Backend, Tensor},
};

use crate::config::ModelConfig;

#[derive(Module, Debug)]
pub struct PredictionModel<B: Backend> {
    fc1: Linear<B>,
    fc2: Linear<B>,
    fc3: Linear<B>,
    fc4: Linear<B>,
    dropout1: Dropout,
    dropout2: Dropout,
}

impl<B: Backend> PredictionModel<B> {
    pub fn new(config: &ModelConfig, device: &B::Device) -> Self {
        let fc1 = LinearConfig::new(config.input_size, config.hidden_sizes[0])
            .init(device);
        let fc2 = LinearConfig::new(config.hidden_sizes[0], config.hidden_sizes[1])
            .init(device);
        let fc3 = LinearConfig::new(config.hidden_sizes[1], config.hidden_sizes[2])
            .init(device);
        let fc4 = LinearConfig::new(config.hidden_sizes[2], config.output_size)
            .init(device);

        let dropout1 = DropoutConfig::new(config.dropout_rates[0]).init();
        let dropout2 = DropoutConfig::new(config.dropout_rates[1]).init();

        Self {
            fc1,
            fc2,
            fc3,
            fc4,
            dropout1,
            dropout2,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.fc1.forward(input);
        let x = burn::tensor::activation::relu(x);
        let x = self.dropout1.forward(x);

        let x = self.fc2.forward(x);
        let x = burn::tensor::activation::relu(x);
        let x = self.dropout2.forward(x);

        let x = self.fc3.forward(x);
        let x = burn::tensor::activation::relu(x);

        let x = self.fc4.forward(x);
        burn::tensor::activation::softmax(x, 1)
    }
}
