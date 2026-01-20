import { useState, useMemo } from "react";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Search, Code2, Layers, Zap, BookOpen, X, ExternalLink } from "lucide-react";
import { apiData, categories } from "@/data/apiData";
import type { APIItem } from "@/data/apiData";

export default function Home() {
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<string>("all");
  const [selectedAPI, setSelectedAPI] = useState<APIItem | null>(null);

  const filteredAPIs = useMemo(() => {
    return apiData.filter((api) => {
      const matchesSearch = api.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        api.description.toLowerCase().includes(searchQuery.toLowerCase());
      const matchesCategory = selectedCategory === "all" || api.category === selectedCategory;
      return matchesSearch && matchesCategory;
    });
  }, [searchQuery, selectedCategory]);

  const stats = useMemo(() => {
    return categories.map(cat => ({
      ...cat,
      count: apiData.filter(api => api.category === cat.id).length
    }));
  }, []);

  return (
    <div className="min-h-screen">
      {/* Hero Section */}
      <section className="border-b border-border bg-gradient-to-br from-background via-card to-secondary/20">
        <div className="container py-20 md:py-32">
          <div className="max-w-4xl mx-auto text-center">
            <div className="inline-block mb-4 px-4 py-1 bg-primary/10 text-primary rounded-full text-sm font-semibold">
              DeepSeek-V3 技术栈
            </div>
            <h1 className="mb-8 bg-gradient-to-r from-foreground to-foreground/70 bg-clip-text text-transparent">
              FlashMLA API 参考文档
            </h1>
            <p className="text-xl md:text-2xl text-muted-foreground mb-12 max-w-3xl mx-auto leading-relaxed">
              深入了解FlashMLA高性能多头稀疏注意力内核库的API。本文档涵盖CUDA原生指令、CUTLASS/CuTe库函数、FlashMLA特有实现以及相关的C++语言特性。
            </p>
            <div className="flex flex-wrap justify-center gap-8 text-center">
              <div className="flex flex-col items-center gap-2 min-w-[120px]">
                <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center">
                  <Code2 className="w-6 h-6 text-primary" />
                </div>
                <div className="text-2xl font-bold">{apiData.length}</div>
                <span className="text-sm text-muted-foreground">个API函数</span>
              </div>
              <div className="flex flex-col items-center gap-2 min-w-[120px]">
                <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center">
                  <Layers className="w-6 h-6 text-primary" />
                </div>
                <div className="text-2xl font-bold">4</div>
                <span className="text-sm text-muted-foreground">个分类</span>
              </div>
              <div className="flex flex-col items-center gap-2 min-w-[120px]">
                <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center">
                  <Zap className="w-6 h-6 text-primary" />
                </div>
                <div className="text-2xl font-bold">SM90/100</div>
                <span className="text-sm text-muted-foreground">GPU架构</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Stats Section */}
      <section className="py-16 bg-muted/20">
        <div className="container">
          <div className="text-center mb-12">
            <h2 className="mb-4">API 分类统计</h2>
            <p className="text-muted-foreground max-w-2xl mx-auto">
              FlashMLA整合了多个技术栈的API，为高性能GPU编程提供完整的工具链
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {stats.map((stat, idx) => (
              <Card 
                key={stat.id} 
                className="border-2 hover:shadow-xl hover:-translate-y-1 transition-all duration-300 overflow-hidden group"
                style={{ animationDelay: `${idx * 100}ms` }}
              >
                <div 
                  className="h-1 w-full transition-all duration-300 group-hover:h-2" 
                  style={{ backgroundColor: stat.color }}
                />
                <CardHeader className="pb-3">
                  <CardTitle className="text-lg flex items-center gap-2">
                    <div 
                      className="w-4 h-4 rounded-full animate-pulse" 
                      style={{ backgroundColor: stat.color }}
                    />
                    {stat.name}
                  </CardTitle>
                  <CardDescription className="text-3xl font-bold pt-2">
                    {stat.count}
                  </CardDescription>
                </CardHeader>
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* API Browser Section */}
      <section className="py-16">
        <div className="container">
          <div className="text-center mb-12">
            <h2 className="mb-4">浏览 API</h2>
            <p className="text-muted-foreground max-w-2xl mx-auto">
              搜索或按分类筛选，查看详细的API文档、参数说明和代码示例
            </p>
          </div>

          {/* Search and Filter */}
          <div className="max-w-4xl mx-auto mb-12 space-y-6">
            <div className="relative">
              <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-muted-foreground" />
              <Input
                type="text"
                placeholder="搜索API名称或描述..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-12 h-14 text-lg border-2 focus-visible:ring-2"
              />
            </div>
            <div className="flex flex-wrap gap-3 justify-center">
              <Badge
                variant={selectedCategory === "all" ? "default" : "outline"}
                className="cursor-pointer px-4 py-2 text-sm transition-all hover:scale-105"
                onClick={() => setSelectedCategory("all")}
              >
                全部 ({apiData.length})
              </Badge>
              {categories.map((cat) => (
                <Badge
                  key={cat.id}
                  variant={selectedCategory === cat.id ? "default" : "outline"}
                  className="cursor-pointer px-4 py-2 text-sm transition-all hover:scale-105"
                  onClick={() => setSelectedCategory(cat.id)}
                  style={{
                    backgroundColor: selectedCategory === cat.id ? cat.color : undefined,
                    borderColor: cat.color,
                    color: selectedCategory === cat.id ? 'white' : cat.color
                  }}
                >
                  {cat.name} ({stats.find(s => s.id === cat.id)?.count})
                </Badge>
              ))}
            </div>
          </div>

          {/* API Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6 max-w-7xl mx-auto">
            {filteredAPIs.map((api) => (
              <Card
                key={api.name}
                className="cursor-pointer hover:shadow-xl hover:-translate-y-1 transition-all duration-300 border-2 group"
                onClick={() => setSelectedAPI(api)}
              >
                <CardHeader>
                  <div className="flex items-center gap-2 mb-3 flex-wrap">
                    <div
                      className="w-3 h-3 rounded-full"
                      style={{ backgroundColor: categories.find(c => c.id === api.category)?.color }}
                    />
                    <span className="text-sm font-medium" style={{ color: categories.find(c => c.id === api.category)?.color }}>
                      {categories.find(c => c.id === api.category)?.name}
                    </span>
                    <span className="text-sm text-muted-foreground">•</span>
                    <span className="text-sm text-muted-foreground">{api.subcategory}</span>
                  </div>
                  <CardTitle className="text-xl font-mono group-hover:text-primary transition-colors">
                    {api.name}
                  </CardTitle>
                  <CardDescription className="line-clamp-3 leading-relaxed pt-2">
                    {api.description}
                  </CardDescription>
                </CardHeader>
              </Card>
            ))}
          </div>

          {filteredAPIs.length === 0 && (
            <div className="text-center py-16">
              <BookOpen className="w-16 h-16 mx-auto mb-4 text-muted-foreground" />
              <p className="text-xl text-muted-foreground">未找到匹配的API</p>
              <p className="text-sm text-muted-foreground mt-2">尝试调整搜索关键词或筛选条件</p>
            </div>
          )}
        </div>
      </section>

      {/* API Detail Modal */}
      {selectedAPI && (
        <div 
          className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50 flex items-center justify-center p-4 animate-in fade-in duration-200"
          onClick={() => setSelectedAPI(null)}
        >
          <Card 
            className="w-full max-w-5xl max-h-[90vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <CardHeader className="sticky top-0 bg-card z-10 border-b">
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1">
                  <div className="flex items-center gap-2 mb-2 flex-wrap">
                    <div
                      className="w-3 h-3 rounded-full"
                      style={{ backgroundColor: categories.find(c => c.id === selectedAPI.category)?.color }}
                    />
                    <span className="text-sm font-medium" style={{ color: categories.find(c => c.id === selectedAPI.category)?.color }}>
                      {categories.find(c => c.id === selectedAPI.category)?.name}
                    </span>
                    <span className="text-sm text-muted-foreground">•</span>
                    <span className="text-sm text-muted-foreground">{selectedAPI.subcategory}</span>
                  </div>
                  <CardTitle className="text-3xl font-mono">{selectedAPI.name}</CardTitle>
                </div>
                <div className="flex items-center gap-2">
                  {selectedAPI.sourceLink && (
                    <a
                      href={selectedAPI.sourceLink}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-2 px-3 py-2 text-sm font-medium rounded-md transition-colors hover:bg-accent"
                      style={{ color: categories.find(c => c.id === selectedAPI.category)?.color }}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <ExternalLink className="w-4 h-4" />
                      查看源码
                    </a>
                  )}
                  <button
                    onClick={() => setSelectedAPI(null)}
                    className="p-2 rounded-md hover:bg-accent transition-colors"
                  >
                    <X className="w-5 h-5" />
                  </button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="pt-6">
              <div className="space-y-6">
                <div>
                  <h3 className="text-lg font-semibold mb-2">描述</h3>
                  <p className="text-muted-foreground leading-relaxed">{selectedAPI.description}</p>
                </div>

                {selectedAPI.signature && (
                  <div>
                    <h3 className="text-lg font-semibold mb-3">函数签名</h3>
                    <pre className="bg-slate-900 text-slate-100 p-4 rounded-lg overflow-x-auto text-sm leading-relaxed">
                      <code>{selectedAPI.signature}</code>
                    </pre>
                  </div>
                )}

                {selectedAPI.parameters && selectedAPI.parameters.length > 0 && (
                  <div>
                    <h3 className="text-lg font-semibold mb-3">参数</h3>
                    <div className="space-y-3">
                      {selectedAPI.parameters.map((param, idx) => (
                        <div key={idx} className="border-l-4 pl-4 py-2" style={{ borderColor: categories.find(c => c.id === selectedAPI.category)?.color }}>
                          <div className="flex items-baseline gap-2 mb-1">
                            <code className="font-mono font-semibold text-base">{param.name}</code>
                            <code className="text-sm text-muted-foreground font-mono">: {param.type}</code>
                            {param.optional && (
                              <Badge variant="outline" className="text-xs">可选</Badge>
                            )}
                            {param.default && (
                              <span className="text-sm text-muted-foreground">= {param.default}</span>
                            )}
                          </div>
                          <p className="text-sm text-muted-foreground leading-relaxed">{param.description}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {selectedAPI.returns && (
                  <div>
                    <h3 className="text-lg font-semibold mb-2">返回值</h3>
                    <p className="text-muted-foreground leading-relaxed">{selectedAPI.returns}</p>
                  </div>
                )}

                {selectedAPI.usage && (
                  <div>
                    <h3 className="text-lg font-semibold mb-2">FlashMLA中的应用</h3>
                    <div className="bg-blue-50 dark:bg-blue-950/20 border-l-4 border-blue-500 p-4 rounded-r-lg">
                      <p className="text-muted-foreground leading-relaxed">{selectedAPI.usage}</p>
                    </div>
                  </div>
                )}

                {selectedAPI.notes && selectedAPI.notes.length > 0 && (
                  <div>
                    <h3 className="text-lg font-semibold mb-3">注意事项</h3>
                    <div className="bg-amber-50 dark:bg-amber-950/20 border-l-4 border-amber-500 p-4 rounded-r-lg space-y-2">
                      {selectedAPI.notes.map((note, idx) => (
                        <p key={idx} className="text-muted-foreground leading-relaxed flex gap-2">
                          <span className="text-amber-600 dark:text-amber-400 font-bold">•</span>
                          <span>{note}</span>
                        </p>
                      ))}
                    </div>
                  </div>
                )}

                {selectedAPI.examples && selectedAPI.examples.length > 0 && (
                  <div>
                    <h3 className="text-lg font-semibold mb-3">代码示例</h3>
                    <div className="space-y-4">
                      {selectedAPI.examples.map((example, idx) => (
                        <div key={idx}>
                          {example.description && (
                            <p className="text-sm text-muted-foreground mb-2">{example.description}</p>
                          )}
                          <pre className="bg-slate-900 text-slate-100 p-4 rounded-lg overflow-x-auto text-sm leading-relaxed">
                            <code>{example.code}</code>
                          </pre>
                          {example.output && (
                            <div className="mt-2">
                              <p className="text-sm font-medium mb-1">输出：</p>
                              <pre className="bg-slate-100 dark:bg-slate-800 p-3 rounded-lg text-sm">
                                <code>{example.output}</code>
                              </pre>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
