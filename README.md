# 🧠 NeuroPulse - AI-driven Synthetic Data Generation

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://neuropulse-gfpejanxhivy3gnsjksmmq.streamlit.app/)

## Overview

NeuroPulse is a user-friendly web application that generates realistic synthetic data using advanced machine learning techniques. Built with Streamlit and powered by CTGAN (Conditional Tabular GAN), it's perfect for researchers, doctors, and students who need privacy-preserving datasets for testing and development.

## Features

- 🔒 **Privacy Protection**: Generates synthetic data without exposing original records
- 🧠 **Advanced ML**: Uses CTGAN to maintain statistical patterns and correlations
- 👥 **User-Friendly**: No coding required - simple web interface
- 📊 **Data Preview**: View original and synthetic data statistics side-by-side
- 💾 **Multiple Formats**: Download synthetic data as CSV or Excel
- 🎨 **Modern UI**: Clean, intuitive interface with progress tracking

## Requirements

- Python 3.8 or higher
- Required packages (install via requirements.txt)

## Installation

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Usage

1. **Upload Dataset**: Use the sidebar to upload your CSV file
2. **Configure**: Set the number of synthetic rows to generate
3. **Generate**: Click "Generate Synthetic Data" to start the process
4. **Review**: Compare statistics between original and synthetic data
5. **Download**: Export your synthetic dataset in CSV or Excel format

## File Structure

```
NeuroPulse/
├── app.py              # Main Streamlit application
├── model.py            # Synthetic data generation logic
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## How It Works

1. **Data Analysis**: The application analyzes your uploaded CSV dataset
2. **Model Training**: CTGAN learns the statistical patterns, distributions, and correlations
3. **Synthetic Generation**: New data is generated that preserves these patterns
4. **Quality Assurance**: The synthetic data maintains statistical properties without copying original records

## Technical Details

- **Model**: CTGAN (Conditional Tabular Generative Adversarial Network)
- **Backend**: Python with Streamlit web framework
- **ML Library**: SDV (Synthetic Data Vault)
- **Data Processing**: Pandas for data manipulation

## Supported Data Types

- Numerical columns (integers, floats)
- Categorical columns
- Mixed datasets with multiple column types

## Best Practices

- Ensure your dataset has at least 2 columns
- For best results, use datasets with 100+ rows
- The quality of synthetic data depends on the quality and size of original data
- Larger datasets may take longer to process

## Privacy & Security

- Original data is never stored or transmitted
- Synthetic data is generated in-memory only
- No copies of original records are included in synthetic output
- Statistical patterns are preserved, but individual records are protected

## Troubleshooting

**Common Issues:**
- **ModuleNotFoundError**: Run `pip install -r requirements.txt`
- **Empty dataset error**: Ensure your CSV file has data and at least 2 columns
- **Memory issues**: Try reducing the number of synthetic rows for large datasets

## License

This project is for educational and research purposes. Please ensure compliance with data privacy regulations when using synthetic data.

## Support

For issues or questions, please check the error messages in the application interface or verify your dataset format.

---

**Built with ❤️ using Streamlit, SDV, and CTGAN**
