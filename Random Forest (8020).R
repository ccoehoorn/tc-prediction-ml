# Install and load necessary libraries
install.packages("ggplot2")
install.packages("randomForest")
install.packages("BlandAltmanLeh")
install.packages("caret")
install.packages("ggfortify")

library(ggplot2)
library(randomForest)
library(BlandAltmanLeh)
library(caret)
library(ggfortify)


# ------------------------
# Figure helper functions (TIFF output)
# ------------------------
make_ba_tiff <- function(actual, predicted, filename,
                         main = "Predicted vs Measured Tc (°C)") {
  mean_values <- (actual + predicted) / 2
  differences <- actual - predicted
  bias <- mean(differences)
  loa_low <- bias - 1.96 * sd(differences)
  loa_high <- bias + 1.96 * sd(differences)

  tiff(filename, width = 6.5, height = 5.5, units = "in", res = 300, compression = "lzw")
  par(mar = c(5, 5, 4, 2) + 0.1)
  plot(mean_values, differences,
       main = main,
       xlab = "Mean of Predicted and Measured Tc (°C)",
       ylab = "Actual Tc - Predicted Tc (°C)",
       pch = 1, col = "black")
  abline(h = bias, col = "blue", lwd = 2)
  abline(h = loa_low, col = "red", lty = 2, lwd = 2)
  abline(h = loa_high, col = "red", lty = 2, lwd = 2)
  dev.off()
}

make_pred_tiff <- function(actual, predicted, filename,
                           main = "Test Data: Actual vs Predicted Tc (°C)") {
  tiff(filename, width = 6.5, height = 5.5, units = "in", res = 300, compression = "lzw")
  par(mar = c(5, 5, 4, 2) + 0.1)
  plot(actual, predicted,
       main = main,
       xlab = "Actual Tc (°C)",
       ylab = "Predicted Tc (°C)",
       pch = 16, col = "blue")
  abline(0, 1, col = "red", lwd = 2)
  dev.off()
}

# ------------------------
# Load & Prepare Data
# ------------------------
# Load the dataset
data <- read.table("data.txt", header = FALSE) #Change data file name

# Assign column names for clarity
colnames(data) <- c("y", "x1", "x2", "x3", "x4", "x5")

# Calculate standardized residuals for outlier detection
mean_y <- mean(data$y)
sd_y <- sd(data$y)
standardized_residuals <- (data$y - mean_y) / sd_y

# Plot standardized residuals
ggplot(data, aes(x = 1:nrow(data), y = standardized_residuals)) +
  geom_point(col = "blue") +
  geom_hline(yintercept = c(-3, 3), col = "red", linetype = "dashed") +
  labs(title = "Standardized Residuals Plot", x = "Observation Index", y = "Standardized Residuals")

# Identify and remove outliers
data_no_outliers <- data[abs(standardized_residuals) <= 3, ]

# Scatter plot with LOESS smoothing to inspect relationships
ggplot(data_no_outliers, aes(x = x1, y = y)) +
  geom_point() +
  geom_smooth(method = "loess", col = "blue") +
  labs(title = "Scatter Plot with LOESS", x = "HR", y = "y")

# ------------------------
# Split Data into Training and Testing Sets
# ------------------------
set.seed(123)  # For reproducibility
train_indices <- sample(1:nrow(data_no_outliers), size = 0.8 * nrow(data_no_outliers))
train_data <- data_no_outliers[train_indices, ]
test_data <- data_no_outliers[-train_indices, ]

# ------------------------
# Train Random Forest Model
# ------------------------
mtry = floor(ncol(train_data) / 3)
mtry
tuneRF(train_data[, -1], train_data$y, stepFactor = 1.5, improve = 0.01)
rf_model <- randomForest(y ~ ., data = train_data, ntree = 500, mtry = 2, importance = TRUE)

# View the summary of the fitted model
print(rf_model)

# ------------------------
# Make Predictions
# ------------------------
test_data$predicted_y <- predict(rf_model, newdata = test_data)

# ------------------------
# Display 100 Random Predictions in a Table
# ------------------------

# Ensure we don't sample more than the available test data
num_samples <- min(100, nrow(test_data))

# Randomly sample 100 results
set.seed(123)  # For reproducibility
random_indices <- sample(1:nrow(test_data), num_samples, replace = FALSE)

# Create results table with sampled predictions
results_table <- data.frame(
  "Actual y" = test_data$y[random_indices],
  "Predicted y" = test_data$predicted_y[random_indices],
  "Difference" = test_data$y[random_indices] - test_data$predicted_y[random_indices]
)

# Print the table
print(results_table)

# ------------------------
# Evaluate Model Performance
# ------------------------
# Mean Squared Error (MSE)
mse <- mean((test_data$y - test_data$predicted_y)^2)
print(paste("Mean Squared Error:", mse))

# Root Mean Squared Error (RMSE)
rmse <- sqrt(mse)
print(paste("Root Mean Squared Error:", rmse))

# Mean Absolute Error (MAE)
mae <- mean(abs(test_data$y - test_data$predicted_y))
print(paste("Mean Absolute Error:", mae))

# ------------------------
# Calculate R-Squared (R²) & Adjusted R-Squared (R²adj)
# ------------------------
sst <- sum((test_data$y - mean(test_data$y))^2)  # Total sum of squares
sse <- sum((test_data$y - test_data$predicted_y)^2)  # Sum of squared errors
r_squared <- 1 - (sse / sst)  # Standard R²

# Number of observations & predictors
n <- nrow(test_data)  # Total samples
p <- ncol(train_data) - 1  # Number of predictors (excluding target variable y)

# Adjusted R² Formula
r_squared_adj <- 1 - ((1 - r_squared) * (n - 1) / (n - p - 1))

# Print R² and Adjusted R²
print(paste("R-Squared (R²):", round(r_squared, 4)))
print(paste("Adjusted R-Squared (R²adj):", round(r_squared_adj, 4)))

# ------------------------
# Mean Absolute Percentage Error (MAPE)
# ------------------------
mape <- mean(abs((test_data$y - test_data$predicted_y) / test_data$y)) * 100
print(paste("Mean Absolute Percentage Error (MAPE):", round(mape, 2), "%"))

# ------------------------
# Bland-Altman Analysis
# ------------------------
mean_values <- (test_data$y + test_data$predicted_y) / 2
differences <- test_data$y - test_data$predicted_y
bias <- mean(differences)
loa_95_lower <- bias - 1.96 * sd(differences)
loa_95_upper <- bias + 1.96 * sd(differences)

print(paste("Bias:", bias))
print(paste("95% Limits of Agreement:", loa_95_lower, "to", loa_95_upper))

# Generate Bland-Altman Plot
bland.altman.plot(test_data$y, test_data$predicted_y, main = "Bland-Altman Plot (Random Forest)", 
                  xlab = "Mean of Actual and Predicted y", ylab = "Difference (Actual - Predicted y)")
abline(h = bias, col = "blue", lwd = 2)
abline(h = loa_95_lower, col = "red", lty = 2, lwd = 2)
abline(h = loa_95_upper, col = "red", lty = 2, lwd = 2)

# ------------------------
# Actual vs Predicted Scatter Plot
# ------------------------
plot(
  test_data$y, test_data$predicted_y,
  xlab = "Actual y",
  ylab = "Predicted y",
  main = "Actual vs Predicted y on Test Data (Random Forest)",
  pch = 16, col = "blue"
)
abline(0, 1, col = "red", lwd = 2)  # Reference line for perfect predictions

# ------------------------
# Feature Importance Plot
# ------------------------
importance <- importance(rf_model)
varImpPlot(rf_model, main = "Variable Importance in Random Forest")



# ------------------------
# Paper-style figures (match Figure 2 and Figure 3 formatting)
# ------------------------
make_ba_tiff(test_data$y, test_data$predicted_y, "Figure2_BlandAltman_RF_80_20.tiff",
             main = "Predicted vs Measured Tc (°C)")
make_pred_tiff(test_data$y, test_data$predicted_y, "Figure3_TestDataPrediction_RF_80_20.tiff",
               main = "Test Data: Actual vs Predicted Tc (°C)")

