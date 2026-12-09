import {
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  H3,
  LineChart,
  Pill,
  Row,
  Stack,
  Stat,
  Table,
  Text,
  useHostTheme,
} from "cursor/canvas";

const disks = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const largeUiucDiskP90 = [2.85, 3.85, 4.49, 5.89, 6.25, 6.35, 5.21, 4.82, 2.98, 0.05];
const large0429DiskP90 = [2.26, 4.26, 6.40, 12.87, 15.28, 13.52, 12.11, 8.59, 3.84, 0.04];
const target = disks.map(() => 5.4);
const offsets = ["0.05", "0.10", "0.15", "0.20", "0.25", "0.50", "1.00"];
const uiucSensitivity = [16.47, 10.04, 5.65, 5.80, 6.32, 6.01, 5.40];
const data0429Sensitivity = [53.30, 42.65, 32.99, 24.24, 17.11, 10.86, 10.44];

export default function LargeTransformerRealDatasets() {
  const theme = useHostTheme();
  return (
    <Stack gap={20} style={{ padding: 24, maxWidth: 1180, margin: "0 auto", color: theme.text.primary }}>
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>大容量新模型：两个实物数据集结果</H1>
          <Pill active size="sm">Encoder 第2层逐样本反演</Pill>
        </Row>
        <Text tone="secondary">
          6层、320维、8头的新 Cosserat Transformer。每条记录只使用自身的末端位置和末端方向优化隐藏状态；Disk1–Disk9 仅用于离线评分。
        </Text>
      </Stack>

      <Callout tone="warning" title="仿真替代精度提高，但实物状态估计没有同步提高">
        大模型在合成测试集上的碟片 P90 从 2.18 mm 降到 1.56 mm；但同样的第2层反演下，UIUC/Gatech 从小模型的 4.70 mm 上升到 5.40 mm，0429 从 9.34 mm 上升到 10.44 mm。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="5.397 mm" label="UIUC/Gatech 最佳 P90" tone="success" />
        <Stat value="10.437 mm" label="0429 最佳 P90" tone="danger" />
        <Stat value="90.0%" label="UIUC 点误差 ≤5.4 mm" tone="success" />
        <Stat value="67.4%" label="0429 点误差 ≤5.4 mm" tone="danger" />
      </Grid>

      <Grid columns="1fr 1fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">修正前后</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>所有移动碟片三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：pooled P90（mm）；X 轴：实物数据集</Text>
              <BarChart
                categories={["UIUC/Gatech", "0429"]}
                series={[
                  { name: "直接前向", data: [23.34, 64.45], tone: "danger" },
                  { name: "第2层反演", data: [5.40, 10.44], tone: "warning" },
                  { name: "目标", data: [5.4, 5.4], tone: "info" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                Source: UIUC/Gatech n=8；0429 n=35。无逐样本刚体配准。
              </Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="相同反演协议">模型容量对比</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>小模型与大模型第2层反演 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：pooled P90（mm）；X 轴：实物数据集</Text>
              <BarChart
                categories={["UIUC/Gatech", "0429"]}
                series={[
                  { name: "原4层小模型", data: [4.70, 9.34], tone: "success" },
                  { name: "新6层大模型", data: [5.40, 10.44], tone: "warning" },
                  { name: "目标", data: [5.4, 5.4], tone: "info" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                两个模型均从第2个 Encoder block 后优化，每条样本300步。
              </Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.2fr 0.8fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">逐碟片误差</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>大模型反演后各 Disk 三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：逐 Disk P90（mm）；X 轴：moving disk ID</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "UIUC/Gatech", data: largeUiucDiskP90, tone: "success" },
                  { name: "0429", data: large0429DiskP90, tone: "danger" },
                  { name: "5.4 mm 目标", data: target, tone: "info" },
                ]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                Source: 每个 Disk 分别在对应数据集记录上计算 P90。
              </Text>
            </Stack>
          </CardBody>
        </Card>

        <Stack gap={12}>
          <H2>关键读数</H2>
          <Table
            headers={["数据集", "配置", "平均", "P90", "最大", "≤5.4"]}
            rows={[
              ["UIUC/Gatech", "loose", "2.84", "5.40", "8.01", "90.0%"],
              ["0429", "loose", "4.77", "10.44", "19.60", "67.4%"],
            ]}
            columnAlign={["left", "left", "right", "right", "right", "right"]}
            rowTone={["success", "danger"]}
            striped
          />
          <Callout tone="info" title="末端约束已经拟合得很准">
            UIUC/Gatech 的末端位置均值误差为 0.037 mm，0429 为 0.022 mm；两者平均方向误差都低于 0.01°。剩余误差来自中间形状，而不是末端未对齐。
          </Callout>
          <Callout tone="warning" title="0429 的中段仍是瓶颈">
            Disk4–Disk7 的 P90 为 12.11–15.28 mm，明显高于5.4 mm目标。
          </Callout>
        </Stack>
      </Grid>

      <Card>
        <CardHeader trailing="探索性参数扫描">隐藏偏移灵敏度</CardHeader>
        <CardBody>
          <Stack gap={6}>
            <H3>最大隐藏偏移与形状误差 P90</H3>
            <Text size="small" tone="tertiary">Y 轴：pooled P90（mm）；X 轴：最大隐藏偏移</Text>
            <LineChart
              categories={offsets}
              series={[
                { name: "UIUC/Gatech", data: uiucSensitivity, tone: "success" },
                { name: "0429", data: data0429Sensitivity, tone: "danger" },
              ]}
              height={300}
              valueSuffix=" mm"
              beginAtZero
            />
            <Text size="small" tone="quaternary">
              配置选择使用了中间碟片真值，因此“loose 最佳”属于探索性分析，不是盲测调参结果。
            </Text>
          </Stack>
        </CardBody>
      </Card>
    </Stack>
  );
}
