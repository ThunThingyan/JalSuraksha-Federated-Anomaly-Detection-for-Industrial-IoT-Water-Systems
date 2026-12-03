# JalSuraksha: Bounded Recalibration for Drift-Robust Federated Anomaly Detection in Industrial IoT Water Systems

**JalSuraksha** is a federated anomaly detection framework designed for Industrial Internet of Things (IIoT) water systems. It addresses a practical challenge in anomaly detection: sensor behaviour changes over time, causing detection thresholds to become outdated. However, adapting thresholds without safeguards can allow a slow-moving cyberattack to be treated as normal behaviour.

This project introduces **Bounded Recalibration**, a threshold adaptation mechanism that allows controlled adaptation to natural changes while limiting how much an attacker can influence the detection threshold.

## Key Features

- **Federated Anomaly Detection:** Enables multiple clients to collaboratively train a shared anomaly detection model without exchanging their raw process data.
- **Bounded Threshold Recalibration:** Controls threshold growth using a predefined limit based on the duration of the longest known attack.
- **Concept Drift Handling:** Evaluates adaptation to changing sensor and process behaviour.
- **Poisoning Resilience:** Investigates robust aggregation methods against malicious federated clients.
- **Multi-Dataset Evaluation:** Evaluated on SWaT, WADI and BATADAL water-system datasets.
- **Comparative Analysis:** Compares bounded recalibration with frozen thresholds, naive recalibration and several adaptive baselines.

## Problem Statement

Industrial water treatment and distribution systems rely on sensors and programmable logic controllers to monitor physical processes. Anomaly detection systems help identify unusual behaviour that may indicate cyber-physical attacks.

However, two important challenges arise:

1. **Concept Drift:** Sensor values and normal operating conditions can change over time. A fixed detection threshold may consequently generate excessive false alarms.
2. **Malicious Threshold Adaptation:** Continuously updating the threshold using recent observations can allow an attacker to gradually influence the detector until malicious behaviour is accepted as normal.

JalSuraksha addresses these challenges through controlled threshold recalibration and evaluates the robustness of federated aggregation under client poisoning.

## Proposed Methodology

The framework consists of four main layers:

1. **Plant Layer:** Contains the sensors, controllers and industrial process data.
2. **Client Layer:** Each client processes its assigned sensor, stage, line or signal-group data using a local autoencoder.
3. **Federation Layer:** Aggregates the shared model components from participating clients using Federated Averaging (FedAvg).
4. **Deployment Layer:** Processes incoming data streams, monitors anomaly scores and applies bounded threshold recalibration.

### Bounded Recalibration

Each client maintains an anomaly detection threshold. The threshold is updated only after a predefined number of consecutive suspicious windows.

The recalibration mechanism limits threshold growth using:

\[
\text{cap}=G^{P/D}
\]

where:

- \(P\): Number of consecutive suspicious windows required to trigger recalibration.
- \(D\): Duration of the longest known attack, measured in windows.
- \(G\): Maximum tolerated threshold inflation over an attack of duration \(D\).

The threshold is updated towards the 99th percentile of recent reconstruction errors, subject to the growth limit. Thresholds are not decreased by this mechanism.

This design aims to accommodate gradual changes in normal system behaviour without allowing unlimited threshold inflation.

### Federated Learning

Each client uses an autoencoder consisting of:

- A private input layer.
- A shared neural network core.
- A private output layer.

Only the shared core is exchanged during federated training. The model is trained using FedAvg, while the local input and output layers remain client-specific.

### Robust Aggregation

The poisoning experiments investigate the following aggregation and defence methods:

- FedAvg
- Coordinate-wise Median
- Krum
- FedProx
- Update-norm screening

The experiments consider independent attackers, colluding attackers, honest-sized malicious updates and majority poisoning.

## Datasets

The framework is evaluated using three industrial water-system datasets.

| Dataset | Features | Clients | Application |
|---|---:|---:|---|
| SWaT | 28 | 5 | Water treatment |
| WADI | 75 | 9 | Water distribution |
| BATADAL | 36 | 4 | Water distribution |

**Dataset access:**

- [SWaT – iTrust, SUTD](https://itrust.sutd.edu.sg/)
- [WADI – iTrust, SUTD](https://itrust.sutd.edu.sg/)
- [BATADAL Dataset](https://github.com/)

**Note:** SWaT and WADI are subject to their respective dataset access and usage conditions. The datasets are not redistributed in this repository.

## Experimental Configuration

| Parameter | Configuration |
|---|---|
| Federated rounds | 60 |
| Local epochs | 2 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 256 |
| Autoencoder architecture | d–32–16–32–d |
| Threshold percentile | 99th percentile |
| Suspicious-window proportion | 10% |
| Evaluation seeds | 10 for replay experiments |
| Poisoning seeds | 5 |

The implementation uses Python, PyTorch and scikit-learn. Experiments were conducted using a Windows laptop and Kaggle notebooks.

## Experimental Results

### Real-Attack Evaluation

The following table reports the AUROC obtained by the bounded recalibration method and the frozen-threshold baseline.

| Dataset | Frozen Threshold | Bounded Recalibration |
|---|---:|---:|
| SWaT | 0.915 | **0.921** |
| BATADAL | **0.774** | 0.752 |
| WADI | 0.833 | **0.836** |

### False-Alarm Rate

| Dataset | Frozen Threshold | Bounded Recalibration |
|---|---:|---:|
| SWaT | 0.075 | 0.057 |
| BATADAL | 0.514 | **0.046** |
| WADI | 0.012 | 0.010 |

The results indicate that the benefit of bounded recalibration depends on the amount of natural drift in the system.

- **SWaT:** Small improvement in AUROC and fewer false alarms.
- **BATADAL:** A substantial reduction in false alarms, with a small decrease in AUROC.
- **WADI:** Performance remains almost unchanged because the dataset exhibits comparatively little natural drift.

### Robust Aggregation Results

In the SWaT poisoning experiments, coordinate-wise median aggregation provides the most reliable simple defence against several minority-client poisoning scenarios.

However, the experiments also show that robust aggregation methods remain vulnerable to sufficiently powerful colluding majority attacks.

## Limitations

The current implementation has several limitations:

- The longest known attack duration \(D\) depends on operator knowledge and historical attack information.
- Bounded recalibration does not fully address abrupt step changes in system behaviour.
- The method does not provide protection against colluding majority poisoning.
- The benefits vary across datasets and depend on the underlying detector's sensitivity to drift.
- Further evaluation on additional industrial datasets is required.

## Future Work

Planned research directions include:

- Developing plant-specific threshold growth limits.
- Improving adaptation to abrupt concept drift.
- Investigating methods to estimate the longest attack duration when labelled attack history is limited.
- Evaluating optimisation-based poisoning attacks.
- Extending experiments to additional industrial datasets.
- Improving federated aggregation and adaptation strategies.

## Technologies Used

- Python
- PyTorch
- scikit-learn
- NumPy
- Pandas
- Federated Learning
- Autoencoders
- Time-Series Anomaly Detection
- Concept Drift Detection
- Byzantine-Robust Aggregation


## Reproducibility

The experiments use multiple random seeds to evaluate the stability of the proposed method.

To reproduce the reported results:

1. Obtain the SWaT, WADI and BATADAL datasets from their respective sources.
2. Prepare the datasets according to the preprocessing and client-partitioning procedures described in the research paper.
3. Configure the federated training parameters.
4. Train the federated anomaly detection model.
5. Evaluate frozen, naive and bounded recalibration policies.
6. Run the poisoning experiments using the selected aggregation methods.
7. Compare AUROC, false-alarm rate, recall and attack-event detection performance.

Detailed execution commands will be provided alongside the implementation scripts.

## Research Paper

**Title:** JalSuraksha: Bounded Recalibration for Drift-Robust Federated Anomaly Detection in Industrial IoT Water Systems

**Authors:** Thun Thingyan Phoo, Komal Kumari, Sushil Kumar Singh

**Status:** Manuscript in preparation.

## Acknowledgements

The SWaT and WADI datasets were provided by iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design.

## License

A licence will be specified before public release. Please follow the original dataset providers' terms and conditions when using the datasets.
