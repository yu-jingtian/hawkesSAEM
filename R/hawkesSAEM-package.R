#' @useDynLib hawkesSAEM, .registration = TRUE
#' @importFrom Rcpp evalCpp
#' @importFrom RcppParallel RcppParallelLibs
NULL

.onLoad <- function(libname, pkgname) {
  RcppParallel::RcppParallelLibs()
}
