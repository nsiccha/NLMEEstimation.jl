using Documenter, DocumenterVitepress, NLMEEstimation
using AlgebraOfVega: write_vitepress_head
using DocsFits: vitepress_theme_install
include("support.jl")
include("lint.jl") # also defines `pages`

# Figures: DocsFits' script draws them, and AlgebraOfVega supplies what it loads.
# Both write into `src`, which Git ignores there. The site serves every script itself.
let site = joinpath(@__DIR__, "src", ".vitepress")
    vitepress_theme_install(joinpath(site, "theme"))
    write_vitepress_head(joinpath(site, "vega-head.mts"), joinpath(@__DIR__, "src", "public"); source=:vendor)
end

DocsSupport.cache() # Refuse a missing/stale receipt; never run a fit from the build.
makedocs(
    sitename = "NLMEEstimation.jl",
    modules = [NLMEEstimation, NLMEEstimation.ReferenceModels],
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/NLMEEstimation.jl", devurl = "dev", devbranch = "master"),
    pages = pages,
    checkdocs = :exports,
    warnonly = false,
)
let redirect = joinpath(@__DIR__, "build", "index.html")
    isfile(redirect) || write(redirect, """
    <!DOCTYPE html><html><head><meta http-equiv="refresh" content="0; url=dev/"></head>
    <body><a href="dev/">Documentation</a></body></html>
    """)
end
DocumenterVitepress.deploydocs(repo = "github.com/nsiccha/NLMEEstimation.jl",
    devbranch = "master", push_preview = true)
