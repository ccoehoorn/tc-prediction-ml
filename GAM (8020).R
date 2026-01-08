# Install and load necessary libraries
install.packages("ggplot2")
install.packages("mgcv")
install.packages("BlandAltmanLeh")
install.packages("lmtest")
install.packages("car")
install.packages("ggfortify")
library(ggplot2)
library(mgcv)
library(BlandAltmanLeh)
library(lmtest)
library(car)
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

# Scatter plot with LOESS smoothing to inspect relationships (change to x2...)
ggplot(data_no_outliers, aes(x = x1, y = y)) +
  geom_point() +
  geom_smooth(method = "loess", col = "blue") +
  labs(title = "Scatter Plot with LOESS", x = "HR", y = "y")

ggplot(data_no_outliers, aes(x = x2, y = y)) +
  geom_point() +
  geom_smooth(method = "loess", col = "blue") +
  labs(title = "Scatter Plot with LOESS", x = "RR", y = "y")

ggplot(data_no_outliers, aes(x = x3, y = y)) +
  geom_point() +
  geom_smooth(method = "loess", col = "blue") +
  labs(title = "Scatter Plot with LOESS", x = "Tsk", y = "y")

ggplot(data_no_outliers, aes(x = x4, y = y)) +
  geom_point() +
  geom_smooth(method = "loess", col = "blue") +
  labs(title = "Scatter Plot with LOESS", x = "Time", y = "y")

ggplot(data_no_outliers, aes(x = x5, y = y)) +
  geom_point() +
  geom_smooth(method = "loess", col = "blue") +
  labs(title = "Scatter Plot with LOESS", x = "Tsk/min", y = "y")

# Split the data into training and testing sets
set.seed(123)  # For reproducibility
train_indices <- sample(1:nrow(data_no_outliers), size = 0.8 * nrow(data_no_outliers))
train_data <- data_no_outliers[train_indices, ]
test_data <- data_no_outliers[-train_indices, ]

# Fit a GAM model with smoothing terms for predictors
gam_model <- gam(y ~ s(x1) + s(x2) + s(x3, k = 20) + s(x4) + s(x5), data = train_data)

# View the summary of the fitted model
summary(gam_model)

# Plot the smoothing effects
plot(gam_model, pages = 1)

# Predict on the test data
test_data$predicted_y <- predict(gam_model, newdata = test_data)

# Evaluate performance using Mean Squared Error (MSE)
mse <- mean((test_data$y - test_data$predicted_y)^2)
print(paste("Mean Squared Error:", mse))

# Calculate Root Mean Squared Error (RMSE)
rmse <- sqrt(mse)
print(paste("Root Mean Squared Error:", rmse))

# Calculate Mean Absolute Error (MAE)
mae <- mean(abs(test_data$y - test_data$predicted_y))
print(paste("Mean Absolute Error:", mae))

# Calculate Standard Error of the Estimate (SEE)
n <- nrow(test_data)
see <- sqrt(sum((test_data$y - test_data$predicted_y)^2) / (n - 2))
print(paste("Standard Error of the Estimate:", see))

# Calculate Root Mean Squared Deviation (RMSD)
rmsd <- sqrt(mean((test_data$y - test_data$predicted_y)^2))
print(paste("Root Mean Squared Deviation:", rmsd))

# Bland-Altman Plot and Bias Calculation
mean_values <- (test_data$y + test_data$predicted_y) / 2
differences <- test_data$y - test_data$predicted_y
bias <- mean(differences)
error_bias <- see  # Use SEE as the standard error of bias
loa_95_lower <- bias - 1.96 * sd(differences)
loa_95_upper <- bias + 1.96 * sd(differences)

print(paste("Bias:", bias))
print(paste("Standard Error of Bias (SEE):", error_bias))
print(paste("95% Limits of Agreement:", loa_95_lower, "to", loa_95_upper))

# Generate Bland-Altman Plot
bland.altman.plot(test_data$y, test_data$predicted_y, main = "Bland-Altman Plot (No Outliers)", xlab = "Mean of Actual and Predicted y", ylab = "Difference (Actual - Predicted y)")
abline(h = bias, col = "blue", lwd = 2)
abline(h = loa_95_lower, col = "red", lty = 2, lwd = 2)
abline(h = loa_95_upper, col = "red", lty = 2, lwd = 2)

# Plot Actual vs Predicted values for the test data (No Outliers)
plot(
  test_data$y, test_data$predicted_y,
  xlab = "Actual y",
  ylab = "Predicted y",
  main = "Actual vs Predicted y on Test Data (No Outliers)",
  pch = 16, col = "blue"
)
abline(0, 1, col = "red", lwd = 2)  # Reference line for perfect predictions

# Check diagnostics for the fitted GAM
gam.check(gam_model)

# Assumption Testing

# 1. Residual Diagnostics
# Extract residuals and fitted values
gam_residuals <- residuals(gam_model)
gam_fitted <- fitted(gam_model)

# Residual plot: Check for patterns
ggplot(data.frame(Fitted = gam_fitted, Residuals = gam_residuals), aes(x = Fitted, y = Residuals)) +
  geom_point(color = "blue") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  labs(title = "Residuals vs Fitted Values", x = "Fitted Values", y = "Residuals")

# Histogram of residuals: Check for normality
ggplot(data.frame(Residuals = gam_residuals), aes(x = Residuals)) +
  geom_histogram(binwidth = 0.5, fill = "blue", color = "black", alpha = 0.7) +
  labs(title = "Histogram of Residuals", x = "Residuals", y = "Frequency")

# Q-Q plot: Check for normality of residuals
qqnorm(gam_residuals, main = "Q-Q Plot of Residuals")
qqline(gam_residuals, col = "red")

# Shapiro-Wilk test for normality
shapiro_test <- shapiro.test(gam_residuals)
print(shapiro_test)

# 2. Independence of Residuals
# Durbin-Watson test
dw_test <- dwtest(gam_model)
print(dw_test)

# 3. Linearity of Smooth Functions
# Check smoothness adequacy
gam.check(gam_model)

# 4. Multicollinearity Check
# Calculate Variance Inflation Factor (VIF)
vif_gam <- vif(gam_model)
print(vif_gam)

# 5. Homoscedasticity (Constant Variance of Residuals)
# Plot residuals vs fitted values for constant variance
ggplot(data.frame(Fitted = gam_fitted, Residuals = gam_residuals), aes(x = Fitted, y = abs(Residuals))) +
  geom_point(color = "blue") +
  geom_smooth(method = "loess", color = "red") +
  labs(title = "Absolute Residuals vs Fitted Values", x = "Fitted Values", y = "Absolute Residuals")

# 6. Influence Diagnostics
# Cook's distance for influential points
autoplot(gam_model, which = 4, label = TRUE) +
  labs(title = "Cook's Distance for GAM")

# Print assumption testing summary
cat("Shapiro-Wilk Test for Normality of Residuals: W =", shapiro_test$statistic, ", p-value =", shapiro_test$p.value, "\n")
cat("Durbin-Watson Test for Independence: DW statistic =", dw_test$statistic, ", p-value =", dw_test$p.value, "\n")
cat("Variance Inflation Factor (VIF) for Multicollinearity:\n")
print(vif_gam)





# ------------------------
# Paper-style figures (match Figure 2 and Figure 3 formatting)
# ------------------------
make_ba_tiff(test_data$y, test_data$predicted_y, "Figure2_BlandAltman_GAM_80_20.tiff",
             main = "Predicted vs Measured Tc (°C)")
make_pred_tiff(test_data$y, test_data$predicted_y, "Figure3_TestDataPrediction_GAM_80_20.tiff",
               main = "Test Data: Actual vs Predicted Tc (°C)")

