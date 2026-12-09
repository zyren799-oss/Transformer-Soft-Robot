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
const newDiskP90 = [2.30, 4.11, 5.79, 11.11, 12.61, 12.33, 10.61, 7.72, 3.60, 0.03];
const oldDiskP90 = [2.41, 3.86, 4.35, 5.00, 5.42, 6.20, 6.89, 6.16, 5.55, 0.18];
const target = disks.map(() => 5.4);
const offsets = ["0.05", "0.10", "0.15", "0.20", "0.25", "0.50", "1.00"];
const newSensitivity = [51.81, 39.91, 29.11, 19.10, 12.92, 9.34, 10.08];
const oldSensitivity = [19.36, 7.98, 5.52, 5.47, 5.50, 5.69, 5.75];
const source =
  "Source: 0429 physical captures · n=35 · each sample independently optimized from its own tip position and direction · no rigid alignment.";

export default function Encoder2Inversion0429() {
  const theme = useHostTheme();
  return (
    <Stack
      gap={20}
      style={{ padding: 24, maxWidth: 1180, margin: "0 auto", color: theme.text.primary }}
    >
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>0429：第二个 Encoder 隐藏层逐样本反演</H1>
          <Pill active size="sm">每个样本重新求梯度</Pill>
        </Row>
        <Text tone="secondary">
          每组 0429 数据使用自身的 Disk10 实测位置和末端方向，从该样本的驱动输入重新前向到 Encoder 第2层，再独立优化隐藏 token；没有迁移 UIUC 隐藏状态。
        </Text>
      </Stack>

      <Callout tone="warning" title="第二层继续改善，但两个模型仍略有差距或明显未达标">
        新 Cosserat 模型 P90 从第一层探索最佳 9.53 mm 降到 9.34 mm；旧纯位置模型从 5.54 mm 降到 5.47 mm，距离 5.4 mm 只差 0.07 mm。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="9.34 mm" label="新模型 Encoder2 P90" tone="danger" />
        <Stat value="5.47 mm" label="旧模型 Encoder2 P90" tone="warning" />
        <Stat value="88.9%" label="旧模型 ≤5.4 mm 覆盖率" tone="warning" />
        <Stat value="5.4 mm" label="验收目标" tone="info" />
      </Grid>

      <Grid columns="0.8fr 1.2fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">层深度对比</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>0429 pooled 三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：350 个移动碟片点的 pooled P90（mm）</Text>
              <BarChart
                categories={["目标", "新Encoder1", "新Encoder2", "旧Encoder1", "旧Encoder2"]}
                series={[{ name: "P90", data: [5.4, 9.53, 9.34, 5.54, 5.47], tone: "warning" }]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：模型与反演切点
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="单位：mm">第二层逐碟片结果</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>各碟片三维位置误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：35 组样本的逐碟片 P90（mm）</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "新 Cosserat Encoder2", data: newDiskP90, tone: "danger" },
                  { name: "旧纯位置 Encoder2", data: oldDiskP90, tone: "warning" },
                  { name: "5.4 mm 目标", data: target, tone: "info" },
                ]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：moving disk ID
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.15fr 0.85fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="探索性分析">隐藏偏移灵敏度</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>不同最大隐藏偏移下的 pooled P90</H3>
              <Text size="small" tone="tertiary">Y 轴：P90（mm）；X 轴：最大隐藏偏移</Text>
              <LineChart
                categories={offsets}
                series={[
                  { name: "新 Cosserat", data: newSensitivity, tone: "danger" },
                  { name: "旧纯位置", data: oldSensitivity, tone: "warning" },
                ]}
                height={300}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">{source} 参数比较使用中间碟片真值评分，不属于盲测。</Text>
            </Stack>
          </CardBody>
        </Card>

        <Stack gap={10}>
          <H2>最佳探索结果</H2>
          <Table
            headers={["模型", "配置", "平均", "P90", "最大", "≤5.4 mm"]}
            rows={[
              ["新 Cosserat", "offset 0.50", "4.50 mm", "9.34 mm", "16.42 mm", "68.3%"],
              ["旧纯位置", "offset 0.20", "3.42 mm", "5.47 mm", "8.88 mm", "88.9%"],
            ]}
            columnAlign={["left", "left", "right", "right", "right", "right"]}
            rowTone={["danger", "warning"]}
            striped
          />
          <Callout tone="info" title="优化输入没有混用">
            每个样本的损失都使用其自己的末端位置和方向；Disk1–Disk9 从未进入梯度损失，只在优化完成后用于误差统计。
          </Callout>
          <Callout tone="warning" title="主要瓶颈仍在中段">
            新模型 Disk4–Disk7 的 P90 为 10.61–12.61 mm。旧模型主要由 Disk6–Disk9 拉高，P90 为 5.55–6.89 mm。
          </Callout>
        </Stack>
      </Grid>
    </Stack>
  );
}
