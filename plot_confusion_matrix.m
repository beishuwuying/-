clc; clear; close all;

% ===== 混淆矩阵数值（从你的实验结果中填）=====
% 行：真实标签  列：预测标签
% [ TP  FN
%   FP  TN ]
CM = [TP FN; FP TN];

figure;
confusionchart(CM, {'Defect','Good'}, ...
    'RowSummary','row-normalized', ...
    'ColumnSummary','column-normalized');

title('测试样本分类结果混淆矩阵');

% 保存图片
saveas(gcf, 'confusion_matrix_test.png');
