#!/bin/bash
echo "=== FlashMLA API 功能验证 ==="
echo ""
echo "1. 检查API数据文件..."
if [ -f "client/src/data/apiData.ts" ]; then
    echo "   ✓ apiData.ts 存在"
    
    # 检查关键字段
    if grep -q "subcategory:" client/src/data/apiData.ts; then
        echo "   ✓ subcategory 字段存在"
    fi
    
    if grep -q "order:" client/src/data/apiData.ts; then
        echo "   ✓ order 字段存在"
    fi
    
    if grep -q "sourceLink:" client/src/data/apiData.ts; then
        echo "   ✓ sourceLink 字段存在"
    fi
    
    if grep -q "apiData.sort" client/src/data/apiData.ts; then
        echo "   ✓ 排序代码存在"
    fi
    
    # 统计API数量
    api_count=$(grep -c "name: '" client/src/data/apiData.ts)
    echo "   ✓ API总数: $api_count"
fi

echo ""
echo "2. 检查界面文件..."
if [ -f "client/src/pages/Home.tsx" ]; then
    echo "   ✓ Home.tsx 存在"
    
    if grep -q "subcategory" client/src/pages/Home.tsx; then
        echo "   ✓ 子分类显示代码存在"
    fi
    
    if grep -q "sourceLink" client/src/pages/Home.tsx; then
        echo "   ✓ 源代码链接显示代码存在"
    fi
fi

echo ""
echo "3. 示例API数据..."
echo "   第一个API (atomicAdd):"
grep -A 3 "name: 'atomicAdd'" client/src/data/apiData.ts | head -4

echo ""
echo "=== 验证完成 ==="
