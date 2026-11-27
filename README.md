# Intelligent Product Search & Ranking

An end-to-end e-commerce search system focused on retrieval effectiveness, ranking quality, and computational efficiency.

## Problem Statement

E-commerce search systems must retrieve relevant products from large catalogs while handling diverse search queries, vocabulary mismatch, product attributes, and computational constraints.

The objective of this project is to develop and evaluate an effective product search and ranking pipeline using a real-world e-commerce catalog.

The project follows an iterative development approach, where architectural decisions are guided by data analysis, baseline performance, and experimental findings.

## Dataset

The primary dataset is [Wayfair WANDS](https://github.com/wayfair/WANDS), an e-commerce search relevance benchmark containing:

- 42,994 products
- 480 search queries
- 233,448 relevance judgments

WANDS was selected because it provides a product catalog and human-annotated relevance judgments, enabling reproducible evaluation of product retrieval and ranking.

## Evaluation Objectives

- Candidate retrieval effectiveness.
- Ranking quality.
- Inference latency.
- Computational resource consumption.

The evaluation protocol and specific metrics will be established after exploratory data analysis.

## Project Roadmap

- Dataset acquisition and validation
- Exploratory data analysis
- Evaluation protocol
- Lexical retrieval baseline
- Baseline evaluation and error analysis
- Retrieval and ranking improvements
- End-to-end system evaluation
- Search demonstration

Subsequent modeling decisions will be based on experimental evidence.

## Project Status

In development.