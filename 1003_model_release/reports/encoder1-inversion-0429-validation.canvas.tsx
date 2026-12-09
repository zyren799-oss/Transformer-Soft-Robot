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
const newDiskP90 = [2.32, 4.61, 7.65, 12.16, 14.84, 12.86, 11.63, 8.08, 3.73, 0.05];
const oldDiskP90 = [2.46, 3.94, 4.43, 5.14, 5.79, 6.33, 6.76, 6.07, 5.55, 0.19];
const target = disks.map(() => 5.4);
const groups = ["3/6/8", "5/6", "6", "6/9", "789", "parallel"];
const newGroupP90 = [10.50, 13.20, 9.16, 10.56, 10.27, 4.95];
const oldGroupP90 = [5.91, 5.25, 5.76, 4.73, 5.74, 6.09];
const source =
  "Source: 0429 physical captures · n=35 · no rigid alignment · UIUC-selected configs frozen before 0429 scoring.";

export default function Encoder1Inversion0429Validation() {
  const theme = useHostTheme();
  return (
    <Stack
      gap={20}
      style={{ padding: 24, maxWidth: 1180, margin: "0 auto", color: theme.text.primary }}
    >
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>0429 实物数据：Encoder 第1层反演验证</H1>
          <Pill active size="sm">冻结配置 · 35 组</Pill>
        </Row>
        <Text tone="secondary">
          配置在 UIUC/Gatech 数据上确定后直接迁移到 0429。优化只使用 Disk10 位置与末端方向；Disk1–Disk9 仅用于最终评分。
        </Text>
      </Stack>

      <Callout tone="warning" title="新模型未能跨数据集保持 5.4 mm 水平；旧模型接近但仍未通过">
        新 Cosserat 模型 P90 为 10.19 mm。旧纯位置模型 P90 为 5.61 mm，仅比目标高 0.21 mm；在 0429 内重新挑参数也只能到 5.54 mm。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="10.19 mm" label="新模型冻结配置 P90" tone="danger" />
        <Stat value="5.61 mm" label="旧模型冻结配置 P90" tone="warning" />
        <Stat value="88.0%" label="旧模型 ≤5.4 mm 覆盖率" tone="warning" />
        <Stat value="5.4 mm" label="验收目标" tone="info" />
      </Grid>

      <Grid columns="1fr 1fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">逐碟片误差</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>各碟片三维位置误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：35 组样本的逐碟片 P90（mm）</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "新 Cosserat", data: newDiskP90, tone: "danger" },
                  { name: "旧纯位置", data: oldDiskP90, tone: "warning" },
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

        <Card>
          <CardHeader trailing="单位：mm">机械臂配置分组</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>各角度配置的 pooled P90</H3>
              <Text size="small" tone="tertiary">Y 轴：组内全部移动碟片三维误差 P90（mm）</Text>
              <BarChart
                categories={groups}
                series={[
                  { name: "新 Cosserat", data: newGroupP90, tone: "danger" },
                  { name: "旧纯位置", data: oldGroupP90, tone: "warning" },
                ]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：0429 文件夹角度配置简写
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.2fr 0.8fr" gap={20} align="start">
        <Stack gap={10}>
          <H2>冻结配置结果</H2>
          <Table
            headers={["模型", "平均", "P90", "P95", "最大", "≤5.4 mm", "末端均值"]}
            rows={[
              ["新 Cosserat", "4.85 mm", "10.19 mm", "12.28 mm", "17.89 mm", "62.9%", "0.03 mm"],
              ["旧纯位置", "3.45 mm", "5.61 mm", "6.08 mm", "9.00 mm", "88.0%", "0.17 mm"],
            ]}
            columnAlign={["left", "right", "right", "right", "right", "right", "right"]}
            rowTone={["danger", "warning"]}
            striped
          />
          <Text size="small" tone="quaternary">{source}</Text>
        </Stack>

        <Stack gap={12}>
          <H2>解释</H2>
          <Callout tone="info" title="不是角度符号错误">
            新模型采用历史取负角度约定时 P90 为 10.19 mm；改成未取负会恶化到 19.42 mm。
          </Callout>
          <Callout tone="warning" title="末端拟合很好，但中段仍偏离">
            新模型末端位置平均误差仅 0.03 mm、方向约 0.02°，但 Disk4–Disk7 的 P90 为 11.63–14.84 mm，说明末端拟合不能证明中段正确。
          </Callout>
          <Text>
            旧模型在 Disk4–Disk9 略超目标，但整体很接近。新模型则表现出明显的 0429 域偏差，不能直接沿用 UIUC 上的验收结论。
          </Text>
        </Stack>
      </Grid>
    </Stack>
  );
}
