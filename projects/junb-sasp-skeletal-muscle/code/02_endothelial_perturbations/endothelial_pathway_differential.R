# One registered contrast. expression.py supplies control samples first, then treated.
suppressPackageStartupMessages(library(edgeR))
suppressPackageStartupMessages(library(limma))
args <- commandArgs(trailingOnly = TRUE)
n_control <- as.integer(args[1L])
samples <- args[-1L]
counts <- read.delim("counts.tsv", row.names = 1, check.names = FALSE,
                     colClasses = c("character", rep("numeric", length(samples))))
stopifnot(identical(colnames(counts), samples), !anyDuplicated(samples),
          n_control >= 2L, length(samples) - n_control >= 2L)
group <- factor(ifelse(seq_along(samples) <= n_control, "control", "treated"),
                levels = c("control", "treated"))
design <- model.matrix(~ group)
write_tsv <- function(x, filename) {
    write.table(x, filename, sep = "\t", quote = FALSE, row.names = FALSE)
}

y <- DGEList(counts = as.matrix(counts), group = group)
keep <- filterByExpr(y, group = group)
write_tsv(data.frame(gene_id = rownames(y), retained = keep), "filter.tsv")
if (sum(keep) < 2L) stop("Fewer than two genes passed filterByExpr for voom")
raw_lib_size <- y$samples$lib.size
y <- y[keep, , keep.lib.sizes = FALSE]
y <- calcNormFactors(y, method = "TMM")
write_tsv(data.frame(sample = samples, arm = group, full_library_size = raw_lib_size,
                     filtered_library_size = y$samples$lib.size,
                     tmm_factor = y$samples$norm.factors,
                     effective_library_size = y$samples$lib.size * y$samples$norm.factors),
          "libraries.tsv")

v <- voom(y, design, plot = FALSE)
fit <- eBayes(lmFit(v, design))
tab <- topTable(fit, coef = "grouptreated", number = Inf, sort.by = "none",
                adjust.method = "BH", confint = 0.95)
stopifnot(identical(rownames(tab), rownames(y)))
write_tsv(data.frame(gene_id = rownames(tab), tab, moderated_df = fit$df.total),
          "estimates.tsv")
cat(R.version.string, as.character(packageVersion("edgeR")),
    as.character(packageVersion("limma")), sep = "\t")
