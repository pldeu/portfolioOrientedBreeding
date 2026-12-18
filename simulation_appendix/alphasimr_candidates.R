# Export simulated breeding candidates for multi_env.py (same population as alphasimr_strategies.R).
# rep 0 is the calibration cloud; reps 1..n are the candidate sets. z1, z2: standard-normal draws
# reused as trial noise. Usage: Rscript alphasimr_candidates.R <reps> <out.csv>
args <- commandArgs(trailingOnly = TRUE)
# mode "f1" (default): 200 random crosses x 10 F1 progeny, 10 chromosomes (replication).
# mode "dh": inbred wheat-like founders (21 chromosomes), 100 biparental crosses x 20 doubled haploids.
stopifnot("usage: Rscript alphasimr_candidates.R <reps> <out.csv> [rho_g = -0.4] [f1|dh]" = length(args) %in% 2:4)
reps <- as.integer(args[1])
suppressPackageStartupMessages(library(AlphaSimR))
rho <- if (length(args) >= 3) as.numeric(args[3]) else -0.4
mode <- if (length(args) == 4) args[4] else "f1"
stopifnot(mode %in% c("f1", "dh"))
set.seed(1)
founders <- if (mode == "f1") quickHaplo(nInd = 200, nChr = 10, segSites = 1000) else
  quickHaplo(nInd = 100, nChr = 21, segSites = 500, inbred = TRUE)
SP <- SimParam$new(founders)
SP$addTraitA(nQtlPerChr = if (mode == "f1") 100 else 50, mean = c(0, 0), var = c(1, 1),
             corA = matrix(c(1, rho, rho, 1), 2))
pop <- newPop(founders, simParam = SP)
out <- do.call(rbind, lapply(0:reps, function(r) {
  G <- if (mode == "f1") gv(randCross(pop, nCrosses = 200, nProgeny = 10, simParam = SP)) else
    gv(makeDH(randCross(pop, nCrosses = 100, nProgeny = 1, simParam = SP), nDH = 20, simParam = SP))
  data.frame(rep = r, g1 = G[, 1], g2 = G[, 2], z1 = rnorm(nrow(G)), z2 = rnorm(nrow(G)))
}))
write.csv(out, args[2], row.names = FALSE)
cat("wrote", nrow(out), "candidates,", reps, "reps + calibration\n")
