use burn::data::dataset::Dataset;
use csv::ReaderBuilder;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Deserialize;
use std::error::Error;

use crate::config::NormalizationStats;

#[derive(Debug, Clone, Deserialize)]
pub struct EurusdRecord {
    pub rsi1: f64,
    pub rsi2: f64,
    pub rsi3: f64,
    pub rsi4: f64,
    pub rsi5: f64,
    pub rsi6: f64,
    pub stoch1: f64,
    pub stoch2: f64,
    pub stoch3: f64,
    pub stoch4: f64,
    pub stoch5: f64,
    pub stoch6: f64,
    #[serde(rename = "ema20Slope1")]
    pub ema20slope1: f64,
    #[serde(rename = "ema20Slope2")]
    pub ema20slope2: f64,
    #[serde(rename = "ema20Slope3")]
    pub ema20slope3: f64,
    #[serde(rename = "ema20Slope4")]
    pub ema20slope4: f64,
    #[serde(rename = "ema20Slope5")]
    pub ema20slope5: f64,
    #[serde(rename = "ema20Slope6")]
    pub ema20slope6: f64,
    #[serde(rename = "ema50Slope1")]
    pub ema50slope1: f64,
    #[serde(rename = "ema50Slope2")]
    pub ema50slope2: f64,
    #[serde(rename = "ema50Slope3")]
    pub ema50slope3: f64,
    #[serde(rename = "ema50Slope4")]
    pub ema50slope4: f64,
    #[serde(rename = "ema50Slope5")]
    pub ema50slope5: f64,
    #[serde(rename = "ema50Slope6")]
    pub ema50slope6: f64,
    #[serde(rename = "ema100Slope1")]
    pub ema100slope1: f64,
    #[serde(rename = "ema100Slope2")]
    pub ema100slope2: f64,
    #[serde(rename = "ema100Slope3")]
    pub ema100slope3: f64,
    #[serde(rename = "ema100Slope4")]
    pub ema100slope4: f64,
    #[serde(rename = "ema100Slope5")]
    pub ema100slope5: f64,
    #[serde(rename = "ema100Slope6")]
    pub ema100slope6: f64,
    #[serde(rename = "ema200Slope1")]
    pub ema200slope1: f64,
    #[serde(rename = "ema200Slope2")]
    pub ema200slope2: f64,
    #[serde(rename = "ema200Slope3")]
    pub ema200slope3: f64,
    #[serde(rename = "ema200Slope4")]
    pub ema200slope4: f64,
    #[serde(rename = "ema200Slope5")]
    pub ema200slope5: f64,
    #[serde(rename = "ema200Slope6")]
    pub ema200slope6: f64,
    pub std1: f64,
    pub std2: f64,
    pub std3: f64,
    pub std4: f64,
    pub std5: f64,
    pub std6: f64,
    pub mom1: f64,
    pub mom2: f64,
    pub mom3: f64,
    pub mom4: f64,
    pub mom5: f64,
    pub mom6: f64,
    #[serde(rename = "BB_up_percen1")]
    pub bb_up_percen1: f64,
    #[serde(rename = "BB_up_percen2")]
    pub bb_up_percen2: f64,
    #[serde(rename = "BB_up_percen3")]
    pub bb_up_percen3: f64,
    #[serde(rename = "BB_up_percen4")]
    pub bb_up_percen4: f64,
    #[serde(rename = "BB_up_percen5")]
    pub bb_up_percen5: f64,
    #[serde(rename = "BB_up_percen6")]
    pub bb_up_percen6: f64,
    pub cci1: f64,
    pub cci2: f64,
    pub cci3: f64,
    pub cci4: f64,
    pub cci5: f64,
    pub cci6: f64,
    pub force1: f64,
    pub force2: f64,
    pub force3: f64,
    pub force4: f64,
    pub force5: f64,
    pub force6: f64,
    pub macd1: f64,
    pub macd2: f64,
    pub macd3: f64,
    pub macd4: f64,
    pub macd5: f64,
    pub macd6: f64,
    #[serde(rename = "bearsPower1")]
    pub bearspower1: f64,
    #[serde(rename = "bearsPower2")]
    pub bearspower2: f64,
    #[serde(rename = "bearsPower3")]
    pub bearspower3: f64,
    #[serde(rename = "bearsPower4")]
    pub bearspower4: f64,
    #[serde(rename = "bearsPower5")]
    pub bearspower5: f64,
    #[serde(rename = "bearsPower6")]
    pub bearspower6: f64,
    #[serde(rename = "bullsPower1")]
    pub bullspower1: f64,
    #[serde(rename = "bullsPower2")]
    pub bullspower2: f64,
    #[serde(rename = "bullsPower3")]
    pub bullspower3: f64,
    #[serde(rename = "bullsPower4")]
    pub bullspower4: f64,
    #[serde(rename = "bullsPower5")]
    pub bullspower5: f64,
    #[serde(rename = "bullsPower6")]
    pub bullspower6: f64,
    #[serde(rename = "WPR1")]
    pub wpr1: f64,
    #[serde(rename = "WPR2")]
    pub wpr2: f64,
    #[serde(rename = "WPR3")]
    pub wpr3: f64,
    #[serde(rename = "WPR4")]
    pub wpr4: f64,
    #[serde(rename = "WPR5")]
    pub wpr5: f64,
    #[serde(rename = "WPR6")]
    pub wpr6: f64,
    pub close1: f64,
    pub close2: f64,
    pub close3: f64,
    pub close4: f64,
    pub close5: f64,
    pub close6: f64,
    pub hour: f64,
    #[serde(rename = "dayOfWeek")]
    pub dayofweek: f64,
    pub tipo: u8,
}

impl EurusdRecord {
    pub fn to_features(&self) -> Vec<f64> {
        vec![
            self.rsi1,
            self.rsi2,
            self.rsi3,
            self.rsi4,
            self.rsi5,
            self.rsi6,
            self.stoch1,
            self.stoch2,
            self.stoch3,
            self.stoch4,
            self.stoch5,
            self.stoch6,
            self.ema20slope1,
            self.ema20slope2,
            self.ema20slope3,
            self.ema20slope4,
            self.ema20slope5,
            self.ema20slope6,
            self.ema50slope1,
            self.ema50slope2,
            self.ema50slope3,
            self.ema50slope4,
            self.ema50slope5,
            self.ema50slope6,
            self.ema100slope1,
            self.ema100slope2,
            self.ema100slope3,
            self.ema100slope4,
            self.ema100slope5,
            self.ema100slope6,
            self.ema200slope1,
            self.ema200slope2,
            self.ema200slope3,
            self.ema200slope4,
            self.ema200slope5,
            self.ema200slope6,
            self.std1,
            self.std2,
            self.std3,
            self.std4,
            self.std5,
            self.std6,
            self.mom1,
            self.mom2,
            self.mom3,
            self.mom4,
            self.mom5,
            self.mom6,
            self.bb_up_percen1,
            self.bb_up_percen2,
            self.bb_up_percen3,
            self.bb_up_percen4,
            self.bb_up_percen5,
            self.bb_up_percen6,
            self.cci1,
            self.cci2,
            self.cci3,
            self.cci4,
            self.cci5,
            self.cci6,
            self.force1,
            self.force2,
            self.force3,
            self.force4,
            self.force5,
            self.force6,
            self.macd1,
            self.macd2,
            self.macd3,
            self.macd4,
            self.macd5,
            self.macd6,
            self.bearspower1,
            self.bearspower2,
            self.bearspower3,
            self.bearspower4,
            self.bearspower5,
            self.bearspower6,
            self.bullspower1,
            self.bullspower2,
            self.bullspower3,
            self.bullspower4,
            self.bullspower5,
            self.bullspower6,
            self.wpr1,
            self.wpr2,
            self.wpr3,
            self.wpr4,
            self.wpr5,
            self.wpr6,
            self.close1,
            self.close2,
            self.close3,
            self.close4,
            self.close5,
            self.close6,
            self.hour,
            self.dayofweek,
        ]
    }

    pub fn get_label(&self) -> usize {
        self.tipo as usize
    }
}

#[derive(Clone)]
pub struct EurusdDataset {
    pub records: Vec<EurusdRecord>,
    pub normalized: bool,
    pub stats: Option<NormalizationStats>,
}

impl EurusdDataset {
    pub fn from_csv(path: &str) -> Result<Self, Box<dyn Error>> {
        let mut reader = ReaderBuilder::new().from_path(path)?;
        let mut records = Vec::new();

        for result in reader.deserialize() {
            let record: EurusdRecord = result?;
            records.push(record);
        }

        println!("Loaded {} records from {}", records.len(), path);

        Ok(Self {
            records,
            normalized: false,
            stats: None,
        })
    }

    pub fn compute_stats(&self) -> NormalizationStats {
        let num_features = 98;
        let mut means = vec![0.0; num_features];
        let mut stds = vec![0.0; num_features];

        // Compute means
        for record in &self.records {
            let features = record.to_features();
            for (i, &val) in features.iter().enumerate() {
                means[i] += val;
            }
        }
        for mean in &mut means {
            *mean /= self.records.len() as f64;
        }

        // Compute standard deviations
        for record in &self.records {
            let features = record.to_features();
            for (i, &val) in features.iter().enumerate() {
                let diff = val - means[i];
                stds[i] += diff * diff;
            }
        }
        for std in &mut stds {
            *std = (*std / self.records.len() as f64).sqrt();
        }

        NormalizationStats::new(means, stds)
    }

    pub fn normalize(&mut self) {
        if self.normalized {
            return;
        }

        let stats = self.compute_stats();

        for record in &mut self.records {
            let features = record.to_features();
            let normalized = stats.normalize(&features);

            // Update record with normalized values
            record.rsi1 = normalized[0];
            record.rsi2 = normalized[1];
            record.rsi3 = normalized[2];
            record.rsi4 = normalized[3];
            record.rsi5 = normalized[4];
            record.rsi6 = normalized[5];
            record.stoch1 = normalized[6];
            record.stoch2 = normalized[7];
            record.stoch3 = normalized[8];
            record.stoch4 = normalized[9];
            record.stoch5 = normalized[10];
            record.stoch6 = normalized[11];
            record.ema20slope1 = normalized[12];
            record.ema20slope2 = normalized[13];
            record.ema20slope3 = normalized[14];
            record.ema20slope4 = normalized[15];
            record.ema20slope5 = normalized[16];
            record.ema20slope6 = normalized[17];
            record.ema50slope1 = normalized[18];
            record.ema50slope2 = normalized[19];
            record.ema50slope3 = normalized[20];
            record.ema50slope4 = normalized[21];
            record.ema50slope5 = normalized[22];
            record.ema50slope6 = normalized[23];
            record.ema100slope1 = normalized[24];
            record.ema100slope2 = normalized[25];
            record.ema100slope3 = normalized[26];
            record.ema100slope4 = normalized[27];
            record.ema100slope5 = normalized[28];
            record.ema100slope6 = normalized[29];
            record.ema200slope1 = normalized[30];
            record.ema200slope2 = normalized[31];
            record.ema200slope3 = normalized[32];
            record.ema200slope4 = normalized[33];
            record.ema200slope5 = normalized[34];
            record.ema200slope6 = normalized[35];
            record.std1 = normalized[36];
            record.std2 = normalized[37];
            record.std3 = normalized[38];
            record.std4 = normalized[39];
            record.std5 = normalized[40];
            record.std6 = normalized[41];
            record.mom1 = normalized[42];
            record.mom2 = normalized[43];
            record.mom3 = normalized[44];
            record.mom4 = normalized[45];
            record.mom5 = normalized[46];
            record.mom6 = normalized[47];
            record.bb_up_percen1 = normalized[48];
            record.bb_up_percen2 = normalized[49];
            record.bb_up_percen3 = normalized[50];
            record.bb_up_percen4 = normalized[51];
            record.bb_up_percen5 = normalized[52];
            record.bb_up_percen6 = normalized[53];
            record.cci1 = normalized[54];
            record.cci2 = normalized[55];
            record.cci3 = normalized[56];
            record.cci4 = normalized[57];
            record.cci5 = normalized[58];
            record.cci6 = normalized[59];
            record.force1 = normalized[60];
            record.force2 = normalized[61];
            record.force3 = normalized[62];
            record.force4 = normalized[63];
            record.force5 = normalized[64];
            record.force6 = normalized[65];
            record.macd1 = normalized[66];
            record.macd2 = normalized[67];
            record.macd3 = normalized[68];
            record.macd4 = normalized[69];
            record.macd5 = normalized[70];
            record.macd6 = normalized[71];
            record.bearspower1 = normalized[72];
            record.bearspower2 = normalized[73];
            record.bearspower3 = normalized[74];
            record.bearspower4 = normalized[75];
            record.bearspower5 = normalized[76];
            record.bearspower6 = normalized[77];
            record.bullspower1 = normalized[78];
            record.bullspower2 = normalized[79];
            record.bullspower3 = normalized[80];
            record.bullspower4 = normalized[81];
            record.bullspower5 = normalized[82];
            record.bullspower6 = normalized[83];
            record.wpr1 = normalized[84];
            record.wpr2 = normalized[85];
            record.wpr3 = normalized[86];
            record.wpr4 = normalized[87];
            record.wpr5 = normalized[88];
            record.wpr6 = normalized[89];
            record.close1 = normalized[90];
            record.close2 = normalized[91];
            record.close3 = normalized[92];
            record.close4 = normalized[93];
            record.close5 = normalized[94];
            record.close6 = normalized[95];
            record.hour = normalized[96];
            record.dayofweek = normalized[97];
        }

        self.normalized = true;
        self.stats = Some(stats);
    }

    pub fn shuffle(&mut self, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        self.records.shuffle(&mut rng);
    }

    pub fn split(
        &self,
        train_ratio: f64,
        val_ratio: f64,
    ) -> (EurusdDataset, EurusdDataset, EurusdDataset) {
        let total = self.records.len();
        let train_size = (total as f64 * train_ratio) as usize;
        let val_size = (total as f64 * val_ratio) as usize;

        let train_records = self.records[..train_size].to_vec();
        let val_records = self.records[train_size..train_size + val_size].to_vec();
        let test_records = self.records[train_size + val_size..].to_vec();

        let train_dataset = EurusdDataset {
            records: train_records,
            normalized: self.normalized,
            stats: self.stats.clone(),
        };

        let val_dataset = EurusdDataset {
            records: val_records,
            normalized: self.normalized,
            stats: self.stats.clone(),
        };

        let test_dataset = EurusdDataset {
            records: test_records,
            normalized: self.normalized,
            stats: self.stats.clone(),
        };

        println!(
            "Split dataset: train={}, val={}, test={}",
            train_dataset.len(),
            val_dataset.len(),
            test_dataset.len()
        );

        (train_dataset, val_dataset, test_dataset)
    }
}

impl Dataset<EurusdRecord> for EurusdDataset {
    fn get(&self, index: usize) -> Option<EurusdRecord> {
        self.records.get(index).cloned()
    }

    fn len(&self) -> usize {
        self.records.len()
    }
}
