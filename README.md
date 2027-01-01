# Unified Admission Platform

![CI](https://github.com/sanatalat155-dotcom/Admission_Prediction/actions/workflows/ci.yml/badge.svg)

A Flask and scikit-learn web application for student admission prediction and AI-powered counseling.

## Features
- **Admission Prediction:** Predicts admission likelihood using a trained Logistic Regression model (`logistic_model.pkl`).
- **AI Counseling:** Integrates with the Gemini API for interactive admission guidance.
- **Automated CI:** Runs `ruff` linting and `pytest` checks on every push via GitHub Actions.
- **Docker Ready:** Includes a `Dockerfile` for containerized deployment with Gunicorn.

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
