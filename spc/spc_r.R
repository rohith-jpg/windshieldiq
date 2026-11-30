# SPC in R with the qcc package (same analysis as spc_python.py).
# First run:  python dashboards/export_for_bi.py   (creates the CSVs this reads)
# Then:       Rscript spc/spc_r.R
# Install once: install.packages("qcc")

library(qcc)

meas <- read.csv("output/bi/process_measurements.csv")
insp <- read.csv("output/bi/inspections.csv")

dir.create("output/spc_r", showWarnings = FALSE, recursive = TRUE)

# I chart: furnace temperature, Tempering Pre-Assembly L2
ft <- subset(meas, variable == "furnace_temp_C" & line == "Tempering Pre-Assembly L2")
ft <- ft[order(ft$ts), ]
png("output/spc_r/i_chart_furnace_tempering_L2.png", width = 1100, height = 500)
q_i <- qcc(ft$value, type = "xbar.one", title = "I chart - furnace temp, Tempering Pre-Assembly L2")
dev.off()

# Capability (spec 628-652 C)
png("output/spc_r/capability_furnace_tempering_L2.png", width = 900, height = 600)
process.capability(q_i, spec.limits = c(628, 652))
dev.off()

# p chart: daily defect rate, Tempering Pre-Assembly L2
t2 <- subset(insp, line == "Tempering Pre-Assembly L2")
daily <- aggregate(cbind(defect = result != "PASS", n = 1) ~ prod_date, data = t2, FUN = sum)
png("output/spc_r/p_chart_tempering_L2.png", width = 1100, height = 500)
qcc(daily$defect, sizes = daily$n, type = "p", labels = daily$prod_date,
    title = "p chart - daily defect rate, Tempering Pre-Assembly L2")
dev.off()

# Pareto of defect types
d <- table(insp$defect_type[insp$result != "PASS"])
png("output/spc_r/pareto_defects.png", width = 900, height = 600)
pareto.chart(sort(d, decreasing = TRUE), main = "Pareto - defect types")
dev.off()

cat("R SPC charts saved to output/spc_r/\n")
