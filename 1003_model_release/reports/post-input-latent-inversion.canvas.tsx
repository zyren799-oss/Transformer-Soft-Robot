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
const newControlP90 = [2.42, 4.58, 7.95, 13.66, 19.37, 24.59, 22.14, 13.29, 5.65, 3.46];
const newHiddenP90 = [2.34, 2.75, 3.53, 5.74, 6.20, 7.80, 6.67, 6.22, 3.31, 0.23];
const newEncoder1P90 = [2.53, 3.35, 3.47, 4.91, 4.98, 5.84, 4.87, 5.33, 3.46, 0.07];
const oldEncoder1P90 = [2.27, 4.16, 5.97, 8.29, 8.97, 7.89, 7.52, 5.67, 6.06, 0.15];
const target = disks.map(() => 5.4);
const source =
  "Source: UIUC/Gatech expData_newfolder.m · strict compatible subset n=8 · 300 Adam steps · pooled 3D disk-point errors.";

export default function PostInputLatentInversion() {
  const theme = useHostTheme();
  return (
    <Stack
      gap={20}
      style={{ padding: 24, maxWidth: 1180, margin: "0 auto", color: theme.text.primary }}
    >
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>反演切点深度：驱动层到 Encoder 第1层</H1>
          <Pill active size="sm">新模型首次通过 P90 目标</Pill>
        </Row>
        <Text tone="secondary">
          拉绳和十个角度保持固定。最新方法先执行输入投影与第一个 Transformer Encoder block，再直接优化该 block 的输出，其余层和输出头保持冻结。
        </Text>
      </Stack>

      <Callout tone="success" title="Encoder 第1层反演达到 P90 ≤ 5.4 mm">
        新 Cosserat 网络的 pooled P90 从驱动层的 16.29 mm、投影层的 6.09 mm，进一步降到 4.99 mm；93.8% 的碟片点误差不超过 5.4 mm，最大误差 6.70 mm。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="4.99 mm" label="新模型 Encoder1 反演 P90" tone="success" />
        <Stat value="2.86 mm" label="新模型平均误差" tone="success" />
        <Stat value="6.70 mm" label="新模型最大误差" tone="warning" />
        <Stat value="93.8%" label="新模型 ≤5.4 mm 覆盖率" tone="success" />
      </Grid>

      <Grid columns="0.8fr 1.2fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="越低越好">方法与网络对比</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>整体三维位置误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：80 个移动碟片点的 pooled P90（mm）</Text>
              <BarChart
                categories={["目标", "新驱动层", "新投影层", "新Encoder1", "旧驱动层", "旧Encoder1"]}
                series={[{ name: "P90", data: [5.4, 16.29, 6.09, 4.99, 8.47, 7.61], tone: "warning" }]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：目标或模型—反演层组合
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="单位：mm">逐碟片深度对比</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>逐碟片三维位置误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：跨 8 个样本的逐碟片 P90（mm）</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "新模型：驱动层反演", data: newControlP90, tone: "danger" },
                  { name: "新模型：投影层反演", data: newHiddenP90, tone: "warning" },
                  { name: "新模型：Encoder1反演", data: newEncoder1P90, tone: "success" },
                  { name: "旧纯位置：Encoder1反演", data: oldEncoder1P90, tone: "neutral" },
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

      <Grid columns="1.2fr 0.8fr" gap={20} align="start">
        <Stack gap={10}>
          <H2>同条件结果</H2>
          <Table
            headers={["冻结网络", "反演变量", "平均", "P90", "最大", "≤5.4 mm"]}
            rows={[
              ["新 Cosserat", "11 个驱动量", "7.51 mm", "16.29 mm", "27.29 mm", "51.2%"],
              ["新 Cosserat", "投影后隐藏 token", "3.34 mm", "6.09 mm", "9.37 mm", "77.5%"],
              ["新 Cosserat", "Encoder1 输出", "2.86 mm", "4.99 mm", "6.70 mm", "93.8%"],
              ["旧纯位置", "11 个驱动量", "4.02 mm", "8.47 mm", "13.31 mm", "73.8%"],
              ["旧纯位置", "Encoder1 输出", "3.68 mm", "7.61 mm", "10.09 mm", "80.0%"],
            ]}
            columnAlign={["left", "left", "right", "right", "right", "right"]}
            rowTone={["danger", "warning", "success", "warning", "warning"]}
            striped
          />
          <Text size="small" tone="quaternary">{source}</Text>
        </Stack>

        <Stack gap={12}>
          <H2>解释与边界</H2>
          <Callout tone="info" title="为什么再深入一层有效">
            第一个 Encoder block 已把局部驱动特征融合成链式上下文；在这里修正 token，剩余编码层仍能维持形状关联，同时比 11 个驱动变量更容易补偿真实域偏差。
          </Callout>
          <Callout tone="warning" title="形状不再保证对应唯一物理驱动">
            Encoder1 token 可能离开由真实拉绳和角度生成的物理流形。结果适合做形状状态估计，但不能把隐藏层解直接解释成新的驱动命令。
          </Callout>
          <Text>
            最佳偏移上限为 0.50；另外 0.10、0.25 和 1.00 的配置也达到 P90 不超过 5.4 mm。尽管具有一定参数鲁棒性，仍应冻结配置后用新的真实样本独立验收。
          </Text>
        </Stack>
      </Grid>
    </Stack>
  );
}
